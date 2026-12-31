#include "execution/qwen_mtp.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace ae::qwen {
namespace {
using namespace cuda;
constexpr size_t tail_width = 3 * qsa_pool_width;
static_assert(width == 2048 && vocab >= DraftGuides::prefix &&
              (vocab - DraftGuides::prefix) % DraftGuides::ways == 0);

// The draft block has its own quantization, independent of the backbone.
constexpr std::string_view draft_prefix = "blk.40.";
class DraftWeights {
    struct View { const Tensor* tensor; const std::byte* data; };
    std::unordered_map<std::string, View> map_;
public:
    DraftWeights(const Model& model, std::byte* dest) {
        constexpr size_t chunk = 8 * MiB;
        auto staging = std::make_unique_for_overwrite<std::byte[]>(chunk);
        for (auto& part : model.parts) {
            BinaryFile file(part.path);
            for (auto& t : part.tensors) {
                if (!t.name.starts_with(draft_prefix)) continue;
                map_.emplace(t.name.substr(draft_prefix.size()), View{&t, dest});
                for (size_t p = 0; p < t.bytes; p += chunk) {
                    size_t bytes = std::min(chunk, t.bytes - p);
                    file.read(t.offset + p, staging.get(), bytes);
                    check(cudaMemcpy(dest + p, staging.get(), bytes, cudaMemcpyHostToDevice));
                }
                dest += t.bytes;
            }
        }
    }

    View weight(const std::string& name, std::initializer_list<uint64_t> shape,
                std::string_view format) const {
        auto [t, data] = map_.at(name + ".weight");
        if ((!format.empty() && t->type != format) ||
            !std::equal(shape.begin(), shape.end(), t->dims.begin(), t->dims.end()))
            throw std::runtime_error("unexpected MTP tensor: " + t->name);
        return {t, data};
    }
    const float* vec(const std::string& name, unsigned size) const {
        return reinterpret_cast<const float*>(weight(name, {size}, "F32").data);
    }
    Matrix matrix(const std::string& name, unsigned in, unsigned out, std::string_view type = {},
                  bool bank = false) const {
        const auto [t, data] = bank ? weight(name, {in, out, 256}, type) : weight(name, {in, out}, type);
        return {data, encoding(t->type), int(in), int(out)};
    }
    Matrix experts(const std::string& name, unsigned in, unsigned out) const {
        return matrix(name, in, out, {}, true);
    }
    Mixer mixer(const std::string& prefix, bool head = false) const {
        return {vec(prefix + "norm", 8192),
                matrix(prefix + (head ? "down" : "down_inject"), 8192, head ? 256 : 260),
                matrix(prefix + "up", 256, 8192)};
    }
};

size_t cache_bytes(unsigned ctx,bool pooled) {
    size_t floats = (pooled?0:2ull * ctx * 512) + qsa_partial_floats;
    if (ctx > qsa_dense_limit) {
        size_t groups = (ctx + 3) / 4;
        floats += groups * (qsa_pool_width + 1) + 3 * tail_width + qsa_selected;
    }
    return floats * sizeof(float);
}
}

uint64_t Mtp::weight_bytes(const Model& model) {
    uint64_t total = 0;
    for (const auto& part : model.parts)
        for (const auto& t : part.tensors)
            if (t.name.starts_with(draft_prefix)) total += t.bytes;
    if (!total) throw std::runtime_error("missing Qwen4 MTP block");
    return total;
}

uint64_t Mtp::workspace_bytes(unsigned ctx,unsigned lanes,bool pooled) {
    return Workspace(window,nullptr,1,true).bytes + lanes*cache_bytes(ctx,pooled);
}

Mtp::Mtp(const Model& model, Matrix input, Vocabulary output, unsigned ctx,KvView kv)
    : context_(ctx), weights_(weight_bytes(model)), scratch_(Workspace(window,nullptr,1,true).bytes),
      cache_(cache_bytes(ctx,kv.pages!=nullptr)), w_(window, scratch_.data(),1,true), input_(input), output_(output) {
    DraftWeights d(model, weights_.data());
    hnorm_ = d.vec("nextn.hnorm", 8192);
    eh_ = d.matrix("nextn.eh_proj", 4096, 2048);
    head_ = d.mixer("nextn.hc_head_", true);
    auto& l = layer_;
    l.attn = d.mixer("hc_attn_");
    l.ffn = d.mixer("hc_ffn_");
    l.projection = d.matrix("attn_output", 4096, 2048);
    l.router = d.matrix("ffn_gate_inp", 2048, 256, "F32");
    l.shared_router = {d.weight("ffn_gate_inp_shexp", {2048}, "F32").data, Encoding::F32, 2048, 1};
    l.experts = {d.experts("ffn_gate_exps", 2048, 512), d.experts("ffn_up_exps", 2048, 512),
                 d.experts("ffn_down_exps", 512, 2048)};
    l.shared = {d.matrix("ffn_gate_shexp", 2048, 512), d.matrix("ffn_up_shexp", 2048, 512),
                d.matrix("ffn_down_shexp", 512, 2048)};
    auto& a = l.attention;
    a = {d.matrix("attn_q", 2048, 8192), d.matrix("attn_k", 2048, 512),
         d.matrix("attn_v", 2048, 512), d.vec("attn_q_norm", 256), d.vec("attn_k_norm", 256)};

    if (ctx > qsa_dense_limit) {
        a.iq = d.matrix("indexer.q_proj", 2048, 512, "BF16");
        a.ik = d.matrix("indexer.k_proj", 2048, 128, "BF16");
        a.inq = d.vec("indexer.q_norm", 128);
        a.ink = d.vec("indexer.k_norm", 128);
    }
    l.attn.down.dense=l.attn.up.dense=output_.dense;
    a.k.dense=a.v.dense=a.ik.dense=output_.dense;
    // The long append borrows the retired backbone mixer. Its old private
    // space holds EH and both HC panels, shared by all lanes on this stream.
    if (output_.dense && output_.dense->half_mix()) {
        Workspace compact(window/2,scratch_.data());
        const auto panel_bytes=[](const Matrix& m) { return size_t(m.cols)*m.rows*2; };
        const auto end=compact.bytes+panel_bytes(eh_)+panel_bytes(l.attn.down)+panel_bytes(l.attn.up);
        if (end<=w_.bytes) {
            w_=compact;
            // FP32 pairing, normalization and gate projection are sequential.
            w_.pair=w_.normal;
            packed_attn_=l.attn;
            auto* dst=scratch_.data()+w_.bytes;
            Stream upload;
            for (auto* m:{&eh_,&packed_attn_.down,&packed_attn_.up}) {
                output_.dense->retain(m->format,m->data,dst,m->cols,m->rows,upload);
                m->expanded=dst;
                dst+=panel_bytes(*m);
            }
            upload.wait();
        }
    }
    bind_cache(d.vec("nextn.enorm",2048),kv);
}

Mtp::Mtp(const Mtp& m,Share,KvView kv)
    : context_(m.context_), weights_(0), scratch_(0), cache_(cache_bytes(context_,kv.pages!=nullptr)), w_(m.w_),
      input_(m.input_), output_(m.output_), eh_(m.eh_), head_(m.head_), packed_attn_(m.packed_attn_),
      layer_(m.layer_), hnorm_(m.hnorm_) {
    bind_cache(m.enorm_,kv);
}

void Mtp::bind_cache(const float* norm,KvView kv) {
    auto& a=layer_.attention;
    const unsigned ctx=context_;
    keys_ = kv.pages ? kv.keys : cache_.data<float>();
    values_ = kv.pages ? kv.values : keys_ + ctx * 512;
    enorm_ = norm;
    index_.pages=kv.pages;
    index_.partials = kv.pages ? cache_.data<float>() : values_ + ctx * 512;
    if (ctx > qsa_dense_limit) {
        auto& idx = index_;
        idx.q = w_.ple;
        idx.k = w_.y;
        idx.qnorm = a.inq;
        idx.knorm = a.ink;
        idx.capacity = int(ctx);
        const unsigned groups = (ctx + 3) / 4;
        idx.pools = idx.partials + qsa_partial_floats;
        idx.tail = idx.pools + groups * qsa_pool_width;
        saved_tail_ = idx.tail + tail_width;
        idx.scores = saved_tail_ + 2 * tail_width;
        idx.selected = reinterpret_cast<int*>(idx.scores + groups);
    }
}

void Mtp::project(const float* prior, const int* ids, int token, int n, cudaStream_t s, Workspace* retired) {
    auto& w = retired ? *retired : w_;
    if (retired) {
        // Each [E|H] half row fits exactly in one FP32 normalization row.
        // The gate arena holds the embedding, then EH, then the mixer gates.
        decode_rows(input_.format,input_.data,w.gate,width,ids,n,width,s);
        pair_half(prior,hnorm_,w.gate,enorm_,w.normal,s,n);
        output_.dense->multiply_half(eh_.expanded,w.normal,w.gate,eh_.cols,eh_.rows,n*4);
        auto tile=w;
        tile.residual=w.gate;
        mixer(packed_attn_,tile,s,n);
    } else {
        // Consume H before overwriting the previous draft residual.
        pair_hidden(prior, hnorm_, w.pair, s, n);
        if (ids) decode_rows(input_.format, input_.data, w.residual, width, ids, n, width, s);
        else decode_row(input_.format, input_.data, w.residual, width, token, s);
        pair_embedding(w.residual, enorm_, w.pair, s, n);
        auto projection=eh_;
        if (n>=32) projection.dense=output_.dense;
        projection(w.pair, w.residual, s, n*4);
        mixer(layer_.attn, w, s, n);
    }
    auto& a = layer_.attention;
    a.k(w.x, w.k, s, n);
    a.v(w.x, w.v, s, n);
    if (index_.pools) a.ik(w.x, w.y, s, n);
}

void Mtp::consume(const float* prior, const int* ids, int start, int n, cudaStream_t s, Workspace* retired) {
    if (start < 0 || n < 0 || unsigned(start + n) > context_)
        throw std::out_of_range("MTP history outside context");
    // Keep the old short-row arithmetic and the lane's own QSA tail.
    for (int i=0;i<n;) {
        auto* bulk=eh_.expanded && n-i>=128 ? retired : nullptr;
        auto& w=bulk ? *bulk : w_;
        const int rows=std::min<int>(n-i,bulk ? Workspace::mixer_rows : eh_.expanded ? window/2 : window);
        project(prior+i*8192,ids+i,0,rows,s,bulk);
        auto index=index_;
        if (index.pools) index.k=w.y;
        qsa_append(w.k,w.v,layer_.attention.nk,keys_,values_,index,start+i,rows,s);
        i+=rows;
    }
}

// Teacher forcing commits one fewer KV row than the backbone. Carry its
// partial pool and the pair spanning two consecutive windows independently.
void Mtp::inherit(const Mtp& source,PrefixCopy copy,size_t physical,cudaStream_t stream) {
    if (copy.first) --copy.first;
    --copy.last;
    copy.kv(keys_,source.keys_,copy.src.empty()?context_:physical,2,stream);
    if (index_.tail) {
        copy.pools(index_.pools,source.index_.pools,(context_+3)/4,1,stream);
        check(cudaMemcpyAsync(index_.tail,source.index_.tail,tail_width*sizeof(float),
                              cudaMemcpyDeviceToDevice,stream));
    }
}

void Mtp::experts(Workspace& w,cudaStream_t s,int n) {
    auto& l = layer_;
    mixer(l.ffn, w, s, n);
    l.router(w.x, w.scores, s, n);
    route(w.scores, w.top, s, n);
    if (n>1) group_routes(w.top,n,w.offsets,w.order,w.scores,s);
    shared_expert(l, w, s, n);
    auto run = [&](int p, const float* in, float* out) {
        auto& m = l.experts[p];
        if (n==1) matvec(m.format, m.data, in, out, m.cols, m.rows, s, 8, w.top->ids, p == 2 ? 512 : 0);
        else grouped(m.format,m.data,in,out,m.cols,m.rows,n*8,w.offsets,w.order,nullptr,p==2?1:8,s);
    };
    run(0, w.x, w.hidden);
    run(1, w.x, w.up);
    swiglu(w.hidden, w.up, 4096*n, s);
    run(2, w.hidden, w.routed);
    merge(w.residual, w.low, w.shared, w.shared_score, w.routed, w.top, s, n);
}

const float* Mtp::propose_lanes(std::span<Mtp*> lanes, const float* prior, const int* ids,
                                const int* positions, Backlog pending,
                                float* logits, cudaStream_t s, DraftGuides guides) {
    auto& m=*lanes.front();
    auto& w=m.w_;
    auto& a=m.layer_.attention;
    const int n=int(lanes.size());
    m.project(prior,ids,0,n+int(pending.older.size()+pending.recent.size()),s);
    int offset=n;
    for (auto rows:{pending.older,pending.recent}) if (!rows.empty()) {
        QsaLanes append{};
        for (int i=0;i<int(rows.size());++i) {
            auto& lane=*rows[i].lane;
            auto idx=lane.index_;
            if (idx.pools) idx.k+=(offset+i)*128;
            append.rows[i]={lane.keys_,lane.values_,rows[i].position,idx};
        }
        qsa_append_lanes(w.k+offset*512,w.v+offset*512,a.nk,append,int(rows.size()),s);
        offset+=int(rows.size());
    }
    if (pending.checkpoint) for (auto* lane:lanes) lane->checkpoint(s);
    a.q(w.x,w.q,s,n);
    if (m.index_.pools) a.iq(w.x,m.index_.q,s,n);
    QsaLanes views{};
    for (int i=0;i<n;++i) {
        const auto& lane=*lanes[i];
        auto idx=lane.index_;
        if (idx.pools) {
            idx.q+=i*512;
            idx.k+=i*128;
        }
        views.rows[i]={lane.keys_,lane.values_,0,idx,positions+i};
    }
    qsa_lanes(w.q,w.k,w.v,a.nq,a.nk,w.attn,views,n,s);
    m.layer_.projection(w.attn,w.y,s,n);
    inject(w.residual,w.y,w.low,s,n);
    m.experts(w,s,n);
    mixer(m.head_,w,s,n);
    // The preceding target scores remain live until the new target pass.
    // Reuse the retired expert phase for guided proposals.
    static_assert((window/2)*8*width>=DraftGuides::capacity*vocab);
    if (n<=DraftGuides::capacity && m.output_.guided() &&
        std::all_of(guides.previous,guides.previous+n,[](const auto* p){ return p; })) {
        m.output_.draft(w.x,guides,w.routed,n,s);
        return w.routed;
    }
    m.output_(w.x,logits,s,n);
    return logits;
}

void Mtp::step(const float* prior, int token, int pos, cudaStream_t s) {
    if (unsigned(pos) >= context_ || unsigned(token) >= vocab)
        throw std::out_of_range("invalid MTP cell or token");
    project(prior, nullptr, token, 1, s);
    predict(pos, nullptr, s, nullptr);
}

const float* Mtp::propose(const float* prior, const int* ids, const int* positions,
                          cudaStream_t s, const float* guide, int queued) {
    project(prior, ids, 0, queued+1, s);
    if (queued) {
        QsaLanes append{};
        append.steps=queued;
        append.rows[0]={keys_,values_,0,index_,positions};
        qsa_append_lanes(w_.k,w_.v,layer_.attention.nk,append,1,s);
    }
    return predict(0,positions+queued,s,guide,queued);
}

const float* Mtp::predict(int pos, const int* cursor, cudaStream_t s, const float* guide, int row) {
    auto& a = layer_.attention;
    auto w = w_;
    w.residual+=row*8192;
    w.low+=row*260;
    w.x+=row*width;
    w.k+=row*512;
    w.v+=row*512;
    a.q(w.x, w.q, s);
    if (index_.pools) {
        auto index=index_;
        index.k+=row*128;
        a.iq(w.x, index.q, s);
        qsa_indexed(w.q, w.k, w.v, a.nq, a.nk, keys_, values_, w.attn, index, pos, 1, cursor, s);
    } else {
        qsa_batch(w.q, w.k, w.v, a.nq, a.nk, keys_, values_, w.attn, pos, 1, s, index_.partials, cursor);
    }
    layer_.projection(w.attn, w.y, s);
    inject(w.residual, w.y, w.low, s);
    experts(w,s);
    mixer(head_, w, s);
    if (guide && output_.guided())
        output_.draft(w.x,DraftGuides{guide},w.logits,1,s);
    else output_(w.x, w.logits, s);
    return w.residual;
}

void Mtp::clear_bias(cudaStream_t s) {
    check(cudaMemsetAsync(bias(),0,8192*sizeof(float),s));
}

void Mtp::adjust_forecast(int row,cudaStream_t s) {
    adjust_draft(w_.residual+row*8192,bias(),s);
}

void Mtp::observe_target(const float* target,cudaStream_t s) {
    observe_draft(target,bias(),s);
}

size_t Mtp::tail_bytes() const {
    return index_.pools ? tail_width*sizeof(float) : 0;
}

void Mtp::copy_tail(void* storage,bool restore,cudaStream_t s) {
    if (index_.pools) check(cudaMemcpyAsync(restore?index_.tail:storage,restore?storage:index_.tail,
                                           tail_bytes(),cudaMemcpyDeviceToDevice,s));
}

void Mtp::copy_saved_tail(void* storage,int slot,cudaStream_t s) {
    if (index_.pools) check(cudaMemcpyAsync(storage,saved_tail_+slot*tail_width,tail_bytes(),
                                           cudaMemcpyDeviceToDevice,s));
}

void Mtp::checkpoint(cudaStream_t s,int slot) {
    if (index_.pools) copy_tail(saved_tail_+slot*tail_width,false,s);
}

void Mtp::restore(cudaStream_t s,int slot) {
    if (index_.pools) copy_tail(saved_tail_+slot*tail_width,true,s);
}
}
