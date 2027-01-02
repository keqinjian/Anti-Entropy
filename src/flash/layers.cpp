#include "layers.hpp"
#include "execution/boost_options.hpp"
#include "matrix.hpp"
#include "matrix_int8.hpp"
#include "device.hpp"
#include "slots.hpp"
#include "core/binary_file.hpp"
#include "core/read_view.hpp"
#include "codec/sparse_rows.hpp"
#include "codec/sparse_views.hpp"
#include "draft_pack.hpp"
#ifdef AE_CUDA
#include "decode_timing.hpp"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace ae::flash::detail {
namespace {
constexpr unsigned streams=4, stack=streams*width, rank=320;
constexpr unsigned state=128, keys=16, values=48, qk_width=keys*state;
constexpr unsigned inner=values*state, channels=2*qk_width+inner;
constexpr unsigned q_heads=24, kv_heads=2, head=256, kv=kv_heads*head;
constexpr float eps=1.e-6f;
static_assert(q_heads*head==inner);

bool full(unsigned l) { return l%4==3; }

void check_model(const Container& c) {
    const auto check=[&](const char* key,unsigned value) {
        if (c.meta.at(std::string("qwen4exp.")+key)!=std::to_string(value))
            throw std::invalid_argument(std::string("unexpected Flash geometry: ")+key);
    };
    if (c.meta.at("general.architecture")!="qwen4exp")
        throw std::invalid_argument("Flash requires Qwen3.8 Flash Next GGUF");
    check("block_count",layers); check("embedding_length",width);
    check("hyper_connection.count",streams); check("hyper_connection.low_rank",rank);
    check("full_attention_interval",4); check("attention.head_count",q_heads);
    check("attention.head_count_kv",kv_heads); check("attention.key_length",head);
    check("attention.value_length",head); check("attention.indexer.top_k",full_context);
    check("context_length",max_context);
    check("attention.indexer.head_count",4); check("attention.indexer.key_length",128);
    check("rope.dimension_count",64); check("ssm.state_size",state);
    check("ssm.group_count",keys); check("ssm.time_step_rank",values);
    check("ssm.conv_kernel",4); check("ssm.inner_size",inner);
    check("expert_count",experts); check("expert_used_count",active);
    check("expert_feed_forward_length",hidden); check("expert_shared_feed_forward_length",hidden);
    check("ple.ngram_size",3); check("ple.conv_kernel",4);
    check("ple.heads_per_ngram",8); check("embedding_length_per_layer_input",160);
    if (strings(c,"qwen4exp.ple.layers")!=std::vector<std::string>{"1"} ||
        std::stof(c.meta.at("qwen4exp.rope.freq_base"))!=1.e7f)
        throw std::invalid_argument("expected n-grams at layer 1 and 10M RoPE base");
}

struct Weight {
    const Tensor& t;
    std::unique_ptr<Byte[]> packed;
    Floats scalar;

    Weight(BinaryFile& file,const Tensor& tensor,bool device):t(tensor) {
        if (device) return;
        if (t.type=="F32") {
            scalar.resize(t.bytes/4);
            file.read(t.offset,scalar.data(),t.bytes);
        } else if (t.type=="F16") {
            std::vector<std::uint16_t> half(t.bytes/2);
            file.read(t.offset,half.data(),t.bytes);
            scalar.resize(half.size());
            std::transform(half.begin(),half.end(),scalar.begin(),fp16::scale);
        } else {
            packed=std::make_unique_for_overwrite<Byte[]>(t.bytes);
            file.read(t.offset,packed.get(),t.bytes);
        }
    }

    Projection matrix(unsigned cols,unsigned rows) const {
        if (t.dims.size()!=2 || t.dims[0]!=cols || t.dims[1]!=rows)
            throw std::invalid_argument("unexpected Flash projection "+t.name);
        const auto& c=codec(t);
        if (cols%c.width || cols>stack) throw std::invalid_argument("unaligned Flash row "+t.name);
        return {c,cols,rows,packed.get()};
    }
};

// Keep the trunk packed. Expert slices and the multi-gigabyte PLE table
// stay in the original shards, with bounded per-worker staging buffers.
class Dense {
    Workers& workers_;
    Accelerator* gpu_;
    const bool cpu_int8_;
    std::unordered_map<std::string,Weight> bank_;
public:
    Dense(const Container& c,Workers& pool,Accelerator* gpu,unsigned context,bool cpu_int8):
        workers_(pool),gpu_(gpu),cpu_int8_(cpu_int8) {
        BinaryFile f(c.path);
        std::vector<const Tensor*> sorted;
        for (const auto& t:c.tensors) if (trunk(t,context)) sorted.push_back(&t);
        std::ranges::sort(sorted,{},&Tensor::offset);
        for (auto* t:sorted) {
            bool device=false;
#ifdef AE_CUDA
            device=gpu && Accelerator::owns(*t);
#endif
            bank_.try_emplace(t->name,f,*t,device);
        }
    }
    const float* scale(const std::string& name,unsigned length) const {
        const auto& v=bank_.at(name).scalar;
        if (v.size()!=length) throw std::invalid_argument("unexpected Flash vector "+name);
        return v.data();
    }
    Floats project(const std::string& name,std::span<const float> x,unsigned cols,unsigned out,Crew team={}) const {
        const auto& weight=bank_.at(name+".weight");
        const auto w=weight.matrix(cols,out);
        const auto n=unsigned(x.size()/cols);
        Floats y(n*out);
#ifdef AE_CUDA
        if (!w.data) {
            gpu_->project(weight.t,n,x.data(),y.data());
            return y;
        }
#endif
        // Only the final output matrix opts into the dense CPU path.
        // Attention, hyper-connections, PLE and the BF16 router stay unchanged.
        if (cpu_int8_ && name=="output" && (w.code.name=="Q6_K" || w.code.name=="Q8_0")) {
            if (const auto packed=pack_int8(x.data(),cols,n)) {
                workers_.chunks(out,[&](unsigned lo,unsigned hi) {
                    rows_int8(w,lo,hi,*packed,y.data());
                },team);
                return y;
            }
        }
        auto rows=[&](unsigned lo,unsigned hi){w.rows(lo,hi,n,x.data(),y.data());};
        if (out<128) rows(0,out);
        else workers_.chunks(out,rows,team);
        return y;
    }
    bool ple(const Tensor& table,std::span<const Byte> packed,unsigned pos,unsigned n,
             PleProjections& out,float* history,Crew team,bool compact) const {
#ifdef AE_CUDA
        if (gpu_ && (n>=128 || compact))
            return gpu_->ple(packed,pos,n,out,history,scale("blk.1.ple_norm_key.weight",stack),
                scale("blk.1.ple_norm_query.weight",stack),scale("blk.1.ple_norm_conv.weight",stack),
                scale("blk.1.ple_conv1d.weight",4*stack));
#endif
        Floats emb(n*width);
        expand(codec(table),packed.data(),n*width,emb.data());
        out.key=project("blk.1.ple_key",emb,width,stack,team);
        out.value=project("blk.1.ple_value",emb,width,width,team);
        return false;
    }
    void embed(std::span<const int> ids,Floats& residual,unsigned copies=streams) const {
        auto table=bank_.at("token_embd.weight").matrix(width,vocabulary);
        residual.resize(ids.size()*copies*width);
        for (unsigned i=0; i<ids.size(); ++i) {
            auto* dst=residual.data()+i*copies*width;
            const auto stride=width/table.code.width*table.code.bytes;
            expand(table.code,table.data+std::size_t(ids[i])*stride,width,dst);
            for (unsigned s=1;s<copies;++s) std::copy_n(dst,width,dst+s*width);
        }
    }
};

float silu(float x) { return x*sigmoid(x); }

void rms(float* x,const float* gamma,unsigned n) {
    const float inv=1.f/std::sqrt(dot(x,x,n)/n+eps);
    for (unsigned i=0; i<n; ++i) x[i]=x[i]*inv*gamma[i];
}

void grouped(Floats& x,const float* gamma) {
    for (unsigned i=0; i<x.size(); i+=width) rms(x.data()+i,gamma+i%stack,width);
}

// Each of the four residual streams is normalized separately. The low-rank
// gate collapses the stack; the second gate writes the block back per stream.
struct Mix { Floats x,inject; };
Mix read_hc(const Dense& dense,const std::string& name,Floats normalized,bool final=false) {
    grouped(normalized,dense.scale(name+"_norm.weight",stack));
    auto lo=dense.project(name+"_down",normalized,stack,rank);
    for (float& f:lo) f=silu(f/streams);
    auto gate=dense.project(name+"_up",lo,rank,stack);
    Mix mix;
    mix.x.resize(normalized.size()/streams);
    if (!final) mix.inject=dense.project(name+"_inject",normalized,stack,streams);
    for (unsigned i=0; i<normalized.size(); ++i)
        mix.x[i/stack*width+i%width]+=normalized[i]*sigmoid(gate[i])/streams;
    return mix;
}

void write_hc(Floats& residual,const Floats& injection,const Floats& y) {
    for (unsigned i=0; i<injection.size(); ++i) {
        const auto gain=2*sigmoid(injection[i]/streams);
        const auto* src=y.data()+i/streams*width;
        auto* dst=residual.data()+i*width;
        for (unsigned j=0; j<width; ++j) dst[j]+=gain*src[j];
    }
}

// Causal 4-tap depthwise convolution. Ring entries hold raw GDN projections
// or normalized PLE gates. For dilation 3 the history spans nine positions.
void convolve(float* x,float* history,const float* kernel,unsigned n,unsigned pos,unsigned dilation) {
    const auto period=3*dilation;
    auto* a=history+pos%period*n;
    const auto* b=history+(pos+dilation)%period*n;
    const auto* c=history+(pos+2*dilation)%period*n;
    for (unsigned i=0; i<n; ++i) {
        const auto* k=kernel+4*i;
        const float sum=k[0]*a[i]+k[1]*b[i]+k[2]*c[i]+k[3]*x[i];
        a[i]=x[i];
        x[i]=silu(sum);
    }
}

class Ngrams {
    const Tensor& table_;
    BinaryFile file_;
    std::vector<std::unique_ptr<BinaryFile>> readers_;
    qwen::PleIndex index_;
    Floats history_=Floats(9*stack),alternate_;
    bool guest_=false;
    std::vector<Byte> packed_;
    std::size_t view_limit_;
    static constexpr unsigned stride=90;
    struct Row { unsigned id,offset; };
    using Cache=ae::codec::SparseRows<stride>;
    Cache cache_;

    void read_one(Row r) {
        auto* dst=packed_.data()+r.offset;
        file_.read(table_.offset+std::uint64_t(r.id)*stride,dst,stride);
        cache_.put(r.id,dst);
    }

    void read_views(std::span<Row> rows,std::size_t limit,Workers* parallel,Crew crew) {
        const auto count=parallel ? (crew.end ? crew.end : parallel->size())-crew.begin : 1u;
        const auto align=ReadView::alignment();
        const auto share=limit/count/align*align;
        const bool split=count>1 && share>=2*align && rows.size()>=1024*count;
        auto read=[&](unsigned lo,unsigned hi) {
            codec::sparse_views(file_,table_.offset,table_.bytes,stride,rows.subspan(lo,hi-lo),
                split ? share : limit,[&](Row row,const auto* p) {
                    std::memcpy(packed_.data()+row.offset,p,stride);
                });
        };
        if (split) parallel->chunks(unsigned(rows.size()),read,crew);
        else read(0,unsigned(rows.size()));
        // Distinct row IDs can share a cache slot. Publish in file order
        // only after all readers release their share of the mapping.
        for (auto row:rows) cache_.put(row.id,packed_.data()+row.offset);
    }

public:
    static std::size_t view_bytes(unsigned n) {
        if (n<1024) return 0;
        // Reuse the budget for the FP32 embedding before it is allocated.
        constexpr std::size_t per_token=8192;
        static_assert(per_token+16*sizeof(Row)<=width*sizeof(float));
        const auto align=ReadView::alignment();
        const auto pages=n*per_token/align;
        return pages>=2 ? pages*align : 0;
    }

    static std::size_t cache_bytes(unsigned n,std::uint64_t spare) {
        // At most two windows of immutable rows. A prefix checkpoint and
        // the cross-device ring have first call on the host budget.
        return std::min<std::uint64_t>(n*32,spare/Cache::stride)*Cache::stride;
    }

    Ngrams(const Model& model,const qwen::Plan& layout,unsigned cores)
        :table_(model.find("per_layer_token_embd.weight")),
         file_(model.owner(table_.name).path),index_(model.parts.front()),view_limit_(layout.ple_mapping_bytes),
         cache_(layout.ple_cache_bytes/Cache::stride) {
        if (table_.type!="IQ4_NL" || table_.dims.size()!=2 || table_.dims[0]!=160)
            throw std::invalid_argument("Flash needs the companion IQ4_NL x 160 PLE table");
        if (layout.graph && layout.codec_policy==CodecPolicy::phase && view_limit_)
            for (unsigned i=1;i<cores;++i)
                readers_.push_back(std::make_unique<BinaryFile>(model.owner(table_.name).path));
    }

    void reset() { std::ranges::fill(history_,0.f); }
    void select(bool peer) {
        if (peer==guest_) return;
        if (alternate_.empty()) alternate_.resize(history_.size());
        history_.swap(alternate_);
        guest_=peer;
    }
    void release_peer() { select(false); Floats{}.swap(alternate_); }
    bool guest() const { return guest_; }
    void swap_rows(std::vector<Byte>& rows) { packed_.swap(rows); }
    std::span<float> cell(unsigned pos) { return std::span(history_).subspan(pos%9*stack,stack); }

    void checkpoint(std::byte*& host,CheckpointOp op,CheckpointRows rows) {
        const auto bytes=history_.size()*sizeof(float);
        if (!rows.begin) {
            if (op==CheckpointOp::save) std::memcpy(host,history_.data(),bytes);
            else std::memcpy(history_.data(),host,bytes);
        }
        host+=bytes;
    }

    // A single prefill owns this descriptor. A handoff or cancellation
    // discards any partially gathered window before the next request runs.
    struct Read {
        std::vector<Row> rows;
        std::size_t limit=0,done=0;
        unsigned count=0,hits=0;
    };
    struct Pipeline {
        Read batch;
        PleProjections projections;
        std::span<const int> next;
    };

    void prepare(Read& batch,std::span<const int> ids,unsigned begin,bool parallel) {
        const unsigned n=unsigned(ids.size())-begin;
        batch.count=n*16;
        packed_.resize(batch.count*stride);
        // The complete embedding slab is free until gather returns.
        batch.limit=cache_.size() && n>=1024 ? view_limit_ : std::min(view_limit_,view_bytes(n));
        if (batch.limit || parallel) batch.rows.reserve(batch.count);
        unsigned offset=0;
        for (unsigned i=0; i<n; ++i) {
            for (auto id:index_.ple_rows(ids.first(begin+i+1))) {
                if (unsigned(id)>=table_.dims[1]) throw std::invalid_argument("invalid Flash PLE row");
                if (cache_.get(id,packed_.data()+offset)) ++batch.hits;
                else if (batch.limit || parallel) batch.rows.push_back({unsigned(id),offset});
                else read_one({unsigned(id),offset});
                offset+=stride;
            }
        }
        if (batch.rows.size()<4096 && cache_.size()) batch.limit=0;
        else std::ranges::sort(batch.rows,{},&Row::id);
    }

    void gather(Read& batch,std::span<const int> ids,unsigned begin,qwen::Completion& stats,
                bool prefill,unsigned passes=1,Workers* parallel=nullptr,Crew crew={}) {
        if (batch.count && batch.done==batch.rows.size()) return;
        using Clock=std::chrono::steady_clock;
        const auto start=prefill ? Clock::now() : Clock::time_point{};
        if (!batch.count) prepare(batch,ids,begin,parallel!=nullptr);
        auto rows=std::span(batch.rows).subspan(batch.done);
        rows=rows.first((rows.size()+passes-1)/passes);
        if (!rows.empty() && batch.limit) {
            try { read_views(rows,batch.limit,parallel,crew); }
            catch (const std::runtime_error&) {
                // Filesystems without mapping support still allow offset reads.
                batch.limit=view_limit_=0;
            }
        }
        if (!batch.limit && parallel && !readers_.empty() && rows.size()>=parallel->size()) {
            // A private file cursor per worker, one disjoint destination per
            // miss. Publish cache entries serially after every read retires.
            parallel->jobs(unsigned(rows.size()),[&](unsigned worker,unsigned j) {
                auto& file=worker ? *readers_[worker-1] : file_;
                const auto row=rows[j];
                file.read(table_.offset+std::uint64_t(row.id)*stride,packed_.data()+row.offset,stride);
            },crew);
            for (auto row:rows) cache_.put(row.id,packed_.data()+row.offset);
        } else if (!batch.limit) for (auto row:rows) read_one(row);
        batch.done+=rows.size();
        if (prefill) stats.prefill_relay.ple_read_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }

    void apply(Floats& residual,const Dense& dense,Workers& workers,std::span<const int> ids,unsigned begin,
               qwen::Completion& stats,Crew team={},bool prefill=false,Pipeline* pipe=nullptr,bool packed_verify=false) {
        const unsigned n=unsigned(ids.size())-begin;
        Pipeline local;
        auto& work=pipe ? *pipe : local;
        auto& batch=work.batch;
        // Pipeline crews already own their helpers. Only an isolated, small
        // tile can lend the whole CPU budget to sparse reads.
        const bool parallel=!team.end && !readers_.empty() && n<1024;
#ifdef AE_CUDA
        DecodeTiming::Interval trace(!prefill && n<=3);
#endif
        gather(batch,ids,begin,stats,prefill,1,parallel ? &workers : nullptr);
#ifdef AE_CUDA
        if (trace) std::fprintf(stderr,"ae.flash.read.us,%u,%u,%u,%.2f\n",begin,n,batch.count-batch.hits,trace.us());
#endif
        stats.row_reads+=batch.count;
        stats.row_hits+=batch.hits;
        batch={};
        const bool compact=packed_verify && !prefill && n<=3;
        if (dense.ple(table_,packed_,begin,n,work.projections,history_.data(),team,compact)) return;
        auto& [key,value]=work.projections;
        const auto *kn=dense.scale("blk.1.ple_norm_key.weight",stack),
                   *qn=dense.scale("blk.1.ple_norm_query.weight",stack),
                   *cn=dense.scale("blk.1.ple_norm_conv.weight",stack);
        // Each stream has its own RMS norm. Use one temporary row per
        // worker, leaving the four full residual streams in place.
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
        static const bool simd=cpu::supports_avx2();
#endif
        auto gate=[&](unsigned lo,unsigned hi) {
            float query[width];
            for (auto i=lo;i<hi;++i) {
                const auto c=i%streams*width;
                auto* row=key.data()+i*width;
                auto* dst=residual.data()+i*width;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
                if ((compact || n>=32) && simd) {
                    ple_gate_avx2(row,dst,value.data()+i/streams*width,kn+c,qn+c,cn+c,eps);
                    continue;
                }
#endif
                rms(row,kn+c,width);
                std::copy_n(dst,width,query);
                rms(query,qn+c,width);
                const float score=dot(row,query,width)/std::sqrt(float(width));
                const float g=ple_gain(score,eps);
                for (unsigned j=0;j<width;++j) {
                    row[j]=g*value[i/streams*width+j];
                    dst[j]+=row[j];
                }
                rms(row,cn+c,width);
            }
        };
        // The whole tile is normalized before convolution. Read its
        // predecessors directly, then commit the final nine rows once.
        const auto* kernel=dense.scale("blk.1.ple_conv1d.weight",4*stack);
        auto filter=[&](unsigned lo,unsigned hi,unsigned first=0,unsigned end=stack) {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
            if (n>=32 && simd)
                return ple_filter_avx2(residual.data(),key.data(),history_.data(),kernel,begin,lo,hi);
#endif
            for (auto i=lo;i<hi;++i) {
                auto tap=[&](unsigned lag) {
                    return i>=lag ? key.data()+(i-lag)*stack :
                           history_.data()+(begin+i+9-lag)%9*stack;
                };
                auto *a=tap(9),*b=tap(6),*c=tap(3),*x=tap(0);
                for (unsigned j=first;j<end;++j) {
                    const auto* k=kernel+4*j;
                    residual[i*stack+j]+=silu(k[0]*a[j]+k[1]*b[j]+k[2]*c[j]+k[3]*x[j]);
                }
            }
        };
        if (compact) {
            // With at most three rows all nonzero lags read the old ring.
            // Each stream can filter immediately after its own gate.
            workers.chunks(n*streams,[&](unsigned lo,unsigned hi) {
                gate(lo,hi);
                for (auto i=lo;i<hi;++i) {
                    const auto col=i%streams*width;
                    filter(i/streams,i/streams+1,col,col+width);
                }
            },team);
        } else if (n<32) {
            gate(0,n*streams);
            filter(0,n);
        } else {
            workers.chunks(n*streams,gate,team);
            workers.chunks(n,filter,team);
        }
        for (unsigned i=n-std::min(9u,n);i<n;++i)
            std::copy_n(key.data()+i*stack,stack,history_.data()+(begin+i)%9*stack);
    }
};

struct Delta {
    Floats taps=Floats(3*channels), memory=Floats(values*state*state);

    Floats run(const Dense& dense,Workers& workers,const std::string& p,const Floats& x,unsigned pos) {
        const auto n=unsigned(x.size()/width);
        auto qkv=dense.project(p+"attn_qkv",x,width,channels);
        auto z=dense.project(p+"attn_gate",x,width,inner);
        auto alpha=dense.project(p+"ssm_alpha",x,width,values);
        auto beta=dense.project(p+"ssm_beta",x,width,values);
        const auto* conv=dense.scale(p+"ssm_conv1d.weight",4*channels);
        const auto* decay=dense.scale(p+"ssm_a",values);
        const auto* bias=dense.scale(p+"ssm_dt.bias",values);
        const auto* norm=dense.scale(p+"ssm_norm.weight",state);

        for (unsigned i=0; i<n; ++i) {
            auto* row=qkv.data()+i*channels;
            convolve(row,taps.data(),conv,channels,pos+i,1);
            for (unsigned h=0; h<keys*2; ++h) {
                float* head_vec=row+h*state;
                float inv=1.f/std::sqrt(dot(head_vec,head_vec,state)+eps);
                if (h<keys) inv/=std::sqrt(float(state));
                for (unsigned j=0; j<state; ++j) head_vec[j]*=inv;
            }
        }
        // Memory is [value head, value channel, key channel]. Consecutive
        // time steps depend on this same head, never on another worker.
        workers.chunks(values,[&](unsigned lo,unsigned hi){
            for (unsigned h=lo; h<hi; ++h) for (unsigned i=0; i<n; ++i) {
                const float* row=qkv.data()+i*channels;
                const float* q=row+(h%keys)*state;
                const float* k=q+qk_width;
                const float* v=row+2*qk_width+h*state;
                const float a=alpha[i*values+h]+bias[h];
                const float d=std::exp(decay[h]*(a>20 ? a : std::log1p(std::exp(a))));
                const float b=sigmoid(beta[i*values+h]);
                auto* gate=z.data()+i*inner+h*state;
                float y[state];
                for (unsigned j=0; j<state; ++j) {
                    float* m=memory.data()+(h*state+j)*state;
                    const float delta=(v[j]-d*dot(k,m,state))*b;
                    for (unsigned t=0; t<state; ++t) m[t]=d*m[t]+delta*k[t];
                    y[j]=dot(q,m,state);
                }
                rms(y,norm,state);
                for (unsigned j=0; j<state; ++j) gate[j]=y[j]*sigmoid(gate[j]);
            }
        });
        return dense.project(p+"ssm_out",z,inner,width);
    }
};

struct Rotation {
    float sine[32],cosine[32];
    explicit Rotation(unsigned pos) {
        for (int j=0; j<32; ++j) {
            const float angle=float(pos)*std::pow(1.e7f,-float(j)/32);
            sine[j]=std::sin(angle);
            cosine[j]=std::cos(angle);
        }
    }
    void apply(float* x,const float* weight,unsigned n=head) const {
        rms(x,weight,n);
        for (int i=0; i<32; ++i) {
            const float a=x[i], b=x[i+32];
            x[i]=a*cosine[i]-b*sine[i];
            x[i+32]=a*sine[i]+b*cosine[i];
        }
    }
};

// A completed group contributes a single index key. The last three keys
// stay unpooled until the next chunk supplies their fourth member.
struct Index {
    static constexpr unsigned heads=4, dim=128, selected=full_context/4;
    Floats pools;
    std::array<float,3*dim> tail;
    explicit Index(unsigned context):pools(pool_rows(context)*dim) {}

    std::vector<unsigned> rank(const Dense& dense,Workers& workers,const std::string& p,
                               const Floats& x,unsigned pos) {
        const unsigned n=unsigned(x.size()/width);
        if (pools.empty()) return {};
        auto index_keys=dense.project(p+"indexer.k_proj",x,width,dim);
        const auto* kn=dense.scale(p+"indexer.k_norm.weight",dim);
        for (unsigned i=0;i<n;++i) {
            const unsigned t=pos+i;
            if (t%4!=3) {
                std::copy_n(index_keys.data()+i*dim,dim,tail.data()+t%4*dim);
                continue;
            }
            auto* dst=pools.data()+t/4*dim;
            for (unsigned k=0;k<dim;++k)
                dst[k]=(tail[k]+tail[dim+k]+tail[2*dim+k]+index_keys[i*dim+k])*.25f;
            Rotation(t-3).apply(dst,kn,dim);
        }
        if ((pos+n)/4<=selected) return {};
        auto q=dense.project(p+"indexer.q_proj",x,width,heads*dim);
        const auto* qn=dense.scale(p+"indexer.q_norm.weight",dim);
        std::vector<unsigned> ids(n*selected);
        workers.chunks(n,[&](unsigned lo,unsigned hi) {
            struct Candidate { float score; unsigned group; };
            std::vector<Candidate> candidates((pos+hi)/4);
            for (unsigned i=lo;i<hi;++i) {
                const auto groups=(pos+i+1)/4;
                if (groups<=selected) continue;
                const Rotation rot(pos+i);
                auto* query=q.data()+i*heads*dim;
                for (unsigned h=0;h<heads;++h) rot.apply(query+h*dim,qn,dim);
                for (unsigned g=0;g<groups;++g) {
                    float score=0;
                    for (unsigned h=0;h<heads;++h)
                        score+=std::max(0.f,dot(query+h*dim,pools.data()+g*dim,dim))/std::sqrt(float(dim));
                    candidates[g]={score,g};
                }
                auto* begin=candidates.data();
                std::nth_element(begin,begin+selected,begin+groups,[](Candidate a,Candidate b) {
                    return a.score==b.score ? a.group<b.group : a.score>b.score;
                });
                auto* result=ids.data()+i*selected;
                for (unsigned g=0;g<selected;++g) result[g]=begin[g].group;
                std::sort(result,result+selected);
            }
        });
        return ids;
    }
};

struct Attention {
    Floats key,value;
    Index index;
    explicit Attention(unsigned context):key(kv*context),value(kv*context),index(context) {}

    Floats run(const Dense& dense,Workers& workers,const std::string& p,const Floats& x,unsigned pos) {
        const auto n=unsigned(x.size()/width);
        auto selected=index.rank(dense,workers,p,x,pos);
        auto q=dense.project(p+"attn_q",x,width,2*inner);
        auto k=dense.project(p+"attn_k",x,width,kv);
        auto v=dense.project(p+"attn_v",x,width,kv);
        const auto* kn=dense.scale(p+"attn_k_norm.weight",head);
        const auto* qn=dense.scale(p+"attn_q_norm.weight",head);
        for (unsigned i=0; i<n; ++i) {
            Rotation rot(pos+i);
            for (unsigned h=0; h<kv_heads; ++h) rot.apply(k.data()+i*kv+h*head,kn);
            for (unsigned h=0; h<q_heads; ++h) rot.apply(q.data()+i*2*inner+2*h*head,qn);
        }
        std::copy(k.begin(),k.end(),key.data()+pos*kv);
        std::copy(v.begin(),v.end(),value.data()+pos*kv);
        Floats y(n*inner);
        workers.chunks(n*q_heads,[&](unsigned lo,unsigned hi){
            float scores[full_context+3];
            for (unsigned j=lo; j<hi; ++j) {
                const auto count=pos+j/q_heads+1;
                const auto length=std::min(Index::selected,count/4)*4+count%4;
                auto token=[&](unsigned t) {
                    if (length==count) return t;
                    const unsigned g=t/4<Index::selected ? selected[j/q_heads*Index::selected+t/4] : count/4;
                    return g*4+t%4;
                };
                const auto offset=(j%q_heads)/(q_heads/kv_heads)*head;
                const auto* query=q.data()+2*j*head;
                auto* dst=y.data()+j*head;
                for (unsigned t=0; t<length; ++t)
                    scores[t]=dot(query,key.data()+token(t)*kv+offset,head)/std::sqrt(float(head));
                const float peak=*std::max_element(scores,scores+length);
                float total=0;
                for (unsigned t=0; t<length; ++t) {
                    const float weight=std::exp(scores[t]-peak);
                    total+=weight;
                    const auto* val=value.data()+token(t)*kv+offset;
                    for (unsigned d=0; d<head; ++d) dst[d]+=val[d]*weight;
                }
                for (unsigned d=0; d<head; ++d) dst[d]=dst[d]/total*sigmoid(query[d+head]);
            }
        });
        return dense.project(p+"attn_output",y,inner,width);
    }
};
} // namespace

// One committed token prefix, the PLE ring and the live part of each
// stage's state. Full QSA groups and unfinished keys have separate strides.
static std::size_t checkpoint_size(unsigned context,unsigned position,unsigned completed,bool draft,
                                   bool in_place,auto format) {
    const auto saved=in_place ? 0u : position;
    const auto index=context>full_context ? 128*(saved/4+position%4) : 0;
    const auto recurrent=(completed-completed/4)*(3*channels+values*state*state);
    std::size_t attention=(completed/4)*index;
    for (unsigned l=0;l<completed/4;++l) attention+=2*kv_extent(format(l),saved);
    const auto residual=completed==layers ? 0 : std::size_t(position)*stack;
    const auto rt=draft && completed==layers && position ? stack+(saved ? std::size_t(saved-1)*2*kv : 0) : 0;
    return saved*sizeof(int)+(9*stack+recurrent+attention+residual+rt)*sizeof(float);
}

std::size_t checkpoint_bytes(unsigned context,unsigned position,unsigned completed,bool draft,bool in_place,
                             KvStorage storage) {
    return checkpoint_size(context,position,completed,draft,in_place,[=](unsigned){return storage;});
}

std::size_t checkpoint_bytes(const qwen::Plan& p,unsigned position,unsigned completed,bool in_place) {
    return checkpoint_size(p.context,position,completed,p.mtp!=0,in_place,[&](unsigned l){return p.kv_storage(l);});
}

qwen::Plan plan(const Model& model,const Host& host,const Limits& limits,const qwen::Request& req,
                const Profile* prior,const DraftPack* draft) {
    qwen::detail::require_default_boost_options(req);
    if (!limits.cores || limits.cores>host.cores) throw std::invalid_argument("unavailable Flash CPU cores");
    if (req.cpu_int8 && (!limits.gpus.empty() || req.matmul!=MatmulMode::strict))
        throw std::invalid_argument("Flash CPU INT8 requires CPU-only execution and no other matrix recipe");
    if (req.cpu_int8 && !int8_supported())
        throw std::invalid_argument("Flash CPU INT8 requires AVX2, FMA and F16C");
    if (limits.gpus.size()>layers || (req.split && (limits.gpus.size()!=2 || req.split>=layers)))
        throw std::invalid_argument("Flash needs one layer per GPU and --split 1..47 only supports two GPUs");
    if (!req.context || req.context>max_context || !req.window || req.parallel!=1)
        throw std::invalid_argument("Flash supports one sequence and 1..262144 context tokens");
    if (req.matmul!=MatmulMode::strict && req.matmul!=MatmulMode::flash_iq)
        throw std::invalid_argument("Flash supports --matmul strict or boost");
    if (req.matmul==MatmulMode::flash_iq && (!req.sgemm || !iq_devices(host,limits)))
        throw std::invalid_argument("Flash boost requires SGEMM and at least one SM80+ GPU");
    if (!req.compact || req.prefill_helper || req.replay || req.batch_decode || req.batch_verify ||
        req.lookup || req.kv_pool_tokens ||
        req.projection_cache || req.cpu_experts>8 ||
        req.residency==qwen::Residency::prefix || req.ple_source==qwen::PleSource::map ||
        (req.residency==qwen::Residency::lru && limits.gpus.empty()))
        throw std::invalid_argument("unsupported Flash execution settings");
    unsigned depth=req.mtp;
    if (req.adaptive_mtp && depth!=2) throw std::invalid_argument("Flash auto requires a two-step draft budget");
    if (req.mtp || !req.flash_draft.empty() || draft) {
        if (!req.mtp || req.mtp>2 || req.flash_draft.empty() || !draft || limits.gpus.empty())
            throw std::invalid_argument("Flash draft requires CUDA, --flash-draft DIR and --mtp 1, 2 or auto");
        const bool two=req.dispatch==qwen::Dispatch::graph && draft->experts.type=="Q4_0";
        if (req.adaptive_mtp && (!two || req.window<3 || req.context<3)) depth=1;
        if (req.window<=depth || req.context<=depth)
            throw std::invalid_argument("Flash verification needs one row plus the requested proposals");
        if (depth==2 && !two)
            throw std::invalid_argument("Flash --mtp 2 requires --graph and the Q4_0 RT draft");
        // A reusable draft keeps the final target row and its own K/V
        // prefix. Resident slots and the host budget are checked below.
        if (req.prefix_cache || req.flash_checkpoint_bytes) {
#ifdef AE_CUDA
            const bool paired=draft && draft->experts.type=="Q4_0" && req.prefix_cache &&
                              req.flash_checkpoint_bytes && req.dispatch==qwen::Dispatch::graph &&
                              limits.gpus.size()==2 && req.context<=rt_context_limit && req.window<=max_gpu_rows;
            if (!paired)
                throw std::invalid_argument("Flash draft reuse needs a two-GPU Q4_0 graph, an explicit "
                                            "checkpoint budget, context <= "+std::to_string(rt_context_limit)+
                                            " and window <= "+std::to_string(max_gpu_rows));
#else
            throw std::invalid_argument("Flash draft checkpoints require CUDA");
#endif
        }
    }
    if (model.parts.size()!=2) throw std::invalid_argument("Flash needs both main GGUF shards");
    const auto& part=model.parts.front();
    check_model(part);
    qwen::Plan result{};
    result.context=req.context;
    result.matmul=req.matmul;
    result.cpu_int8=req.cpu_int8;
    if (result.cpu_int8) result.codec_decision="experimental CPU INT8 activations (FFN and Q6/Q8 output, with FP32 fallback)";
    result.mtp=depth;
    result.adaptive_mtp=req.adaptive_mtp;
    result.mtp_cost=req.mtp_cost;
    result.flash_rt_max_proposals=1;
    const bool fitting=req.kv_format==qwen::KvFormat::fit || req.kv_format==qwen::KvFormat::fit_i8 ||
                       req.kv_format==qwen::KvFormat::adaptive;
    if (fitting && (req.dispatch!=qwen::Dispatch::graph || prior))
        throw std::invalid_argument("Flash KV fit and adaptive require --graph and a fresh placement");
    result.kv_layers=layers/4;
    result.kv_capacity=req.context;
    if (req.kv_format==qwen::KvFormat::f16) result.kv_half_layers=result.kv_layers;
    result.kv_prefix8=req.kv_format==qwen::KvFormat::prefix8 && req.context>kv_prefix;
    if (req.kv_format==qwen::KvFormat::i8 || result.kv_prefix8) result.kv_i8_layers=result.kv_layers;
    const auto storage=result.kv_storage();
    if (storage!=KvStorage::f32 && (limits.gpus.empty() || prior))
        throw std::invalid_argument("Flash FP16 and INT8 KV need CUDA and a fresh plan without a saved profile");
    result.codec_policy=req.codec_policy;
    result.handoff=req.handoff;
    result.goal=req.goal;
    result.graph=req.dispatch==qwen::Dispatch::graph;
    result.flash_turn_cache=req.flash_turn_cache;
    result.flash_ahead=req.flash_ahead;
    if (result.flash_ahead && (!result.graph || depth!=2 || req.mtp_cost || limits.gpus.size()!=2 ||
                               limits.cores<2 || !req.prefix_cache || req.codec_policy!=CodecPolicy::phase))
        throw std::invalid_argument("Flash ahead needs two GPUs, two cores, --codec-policy phase, prefix caching, "
                                    "--graph and a two-step Q4 RT draft without cost adaptation");
    if (result.flash_turn_cache && (!req.flash_checkpoint_bytes || !result.graph))
        throw std::invalid_argument("Flash turn cache requires a checkpoint budget and --graph");
    result.flash_parallel_decode=!limits.gpus.empty() && req.dispatch!=qwen::Dispatch::eager;
    if (result.graph && limits.gpus.empty()) throw std::invalid_argument("Flash graph requires CUDA");
    if (result.codec_policy!=CodecPolicy::baseline && limits.gpus.empty())
        throw std::invalid_argument("Flash codec policies require CUDA");
#ifdef AE_CUBLAS
    result.sgemm=req.sgemm && !limits.gpus.empty();
#endif
    if (req.sgemm && !result.sgemm) throw std::invalid_argument("Flash SGEMM needs a GPU and AE_CUBLAS");
    result.parallel=1;
    result.prefix_cache=req.prefix_cache;
    result.window=std::min<unsigned>({req.window,limits.gpus.empty() ? max_rows : max_gpu_rows,req.context});
    if (prior && (req.split || prior->stages.size()!=limits.gpus.size() || limits.gpus.size()<2 ||
                  prior->context!=result.context || !prior->window || prior->window>result.window ||
                  prior->sgemm!=result.sgemm || prior->matmul!=result.matmul || prior->prompt>result.context))
        throw std::invalid_argument("Flash profile requires matching GPUs, context, window and precision with automatic split");
    if (prior) result.window=prior->window;
    result.disk_weights=model.bytes;
    for (const auto& t:part.tensors) if (trunk(t,req.context)) {
        result.host_weights+=host_bytes(t);
        result.disk_weights-=t.bytes;
    }
    result.per_lane_bytes=sizeof(float)*(36*(3*channels+values*state*state)+12*history_floats(req.context,storage)+9*stack);
    // Tokenizer, temporary activations, one compressed projection per worker,
    // and one router buffer that is also reused by the first worker.
    result.workspace=result.per_lane_bytes+(320+4*std::uint64_t(limits.cores))*MiB;
    // One activation pack per expert worker. Gate/Up share it, and release
    // it before packing Down. Reserve the widest possible CPU input.
    if (result.cpu_int8)
        result.workspace+=std::uint64_t(limits.cores)*max_rows*(width/32)*sizeof(Int8Block);
    // CPU sampling and score callbacks share the same two verification rows.
    // A suspended request can still own its pending bonus while a guest runs.
    if (draft) result.workspace+=2*vocabulary*sizeof(float)*(req.flash_checkpoint_bytes ? 2 : 1);
    if (result.prefix_cache) result.workspace+=req.context*sizeof(int);
    if (result.flash_ahead) result.workspace+=req.context*sizeof(int)+6*stack*sizeof(float);
    if (!limits.gpus.empty()) {
#ifdef AE_CUDA
        const auto count=limits.gpus.size();
        const bool wave=count>1 && limits.cores>=count && !req.serial_experts;
        Accelerator::plan(part,host,limits,result,req.split,wave,prior,draft,req.kv_format);
#else
        throw std::invalid_argument("Flash GPU needs the AE_CUDA build");
#endif
    }
    if (result.matmul==MatmulMode::flash_iq && !iq_placement(result))
        throw std::invalid_argument("Flash boost requires a resident packed IQ plan and a prefill window of at least 512 rows");
    // The interrupted request keeps its token IDs while a guest is active.
    if (req.flash_checkpoint_bytes) result.workspace+=req.context*sizeof(int);
    const auto available=std::min(host.free_ram,limits.ram);
    const auto used=result.workspace+result.host_weights;
    require_budget("RAM",used,available);
    if (req.flash_checkpoint_bytes) {
        if (!result.prefix_cache || limits.gpus.empty())
            throw std::invalid_argument("Flash checkpoints require CUDA and prefix caching");
        // A swap can briefly hold both prefixes. Only use host headroom,
        // without shrinking a tile or displacing the stage residual ring.
        result.flash_checkpoint_bytes=std::min<std::uint64_t>({req.flash_checkpoint_bytes,
            available-used,2*checkpoint_bytes(result,req.context)});
        if (draft && (result.resident!=layers || result.slots!=experts))
            throw std::invalid_argument("Flash draft checkpoint requires permanent expert slots");
        // A smaller tile frees host scratch and needs a smaller snapshot.
        // Let automatic window selection retry that placement.
        const auto rows=draft ? result.window : 1u;
        if (result.flash_checkpoint_bytes<checkpoint_bytes(result,rows)) {
            if (draft) throw std::runtime_error("Flash draft checkpoint budget cannot hold a full prefill tile");
            throw std::invalid_argument("Flash checkpoint budget cannot hold one recurrent state");
        }
        result.workspace+=result.flash_checkpoint_bytes;
    }
    if (result.flash_turn_cache && (result.window<512 || result.stages.front().end<2))
        throw std::invalid_argument("Flash turn cache needs at least 512 rows and two layers on the first GPU");
    if (req.ple_source==qwen::PleSource::automatic) {
        result.ple_mapping_bytes=Ngrams::view_bytes(result.window);
        if (phase_policy(req.codec_policy)) {
            const auto spare=available-result.workspace-result.host_weights;
            result.ple_cache_bytes=Ngrams::cache_bytes(result.window,spare);
            result.workspace+=result.ple_cache_bytes;
        }
    }
#ifdef AE_CUDA
    if (result.prefix_cache && phase_policy(result.codec_policy) && !result.stages.empty() && !result.graph)
        Accelerator::place_experts(part,result,available-result.workspace-result.host_weights,
                                   limits.pinned-result.pinned);
    if (req.cpu_experts && result.stages.size()==1 && result.stages.front().host_slots &&
        limits.cores>=4 && result.window>=32 && cpu::supports_avx2()) {
        result.cpu_gate_slots=req.cpu_experts;
        result.cpu_gate_workers=limits.cores-3;
        result.codec_decision+=", host experts on "+std::to_string(result.cpu_gate_workers)+" workers";
    }
#endif
    if (req.cpu_experts && !result.cpu_gate_slots)
        throw std::invalid_argument("Flash CPU experts require one streaming GPU, phase with prefix caching, "
                                    "host slots, at least 4 AVX2 cores and a window of at least 32");
    return result;
}

struct Backbone::Impl {
    Workers workers;
    std::unique_ptr<Accelerator> gpu;
    Dense dense;
    Ngrams ple;
    std::unique_ptr<ExpertGroup> cpu;
    std::vector<Delta> recurrent;
    std::vector<Attention> attention;
    std::vector<qwen::StageInfo> pipeline;
    bool overlap,has_draft,read_ahead,read_decode,packed_verify;
    unsigned mirror;
    unsigned position=0,next_layer=0,resume_rows=0;
    unsigned last_row=0;
    Floats draft_embedding;
#ifdef AE_CUDA
    struct Preview {
        unsigned pos=0,source_rows=0;
        bool guest=false;
        std::array<int,3> tokens{};
        std::array<DraftPick,2> drafts{};
        float floor=.4f;
        Floats undo,residual;
        std::vector<int> history;
    } ahead;
#endif

    Impl(const Model& model,unsigned cores,const qwen::Plan& layout,const DraftPack* draft):
        workers(cores),
#ifdef AE_CUDA
        gpu(layout.stages.empty() ? nullptr : std::make_unique<Accelerator>(model.parts.front(),layout,workers,draft)),
#endif
        dense(model.parts.front(),workers,gpu.get(),layout.context,layout.cpu_int8),ple(model,layout,cores),
        pipeline(layout.stages),overlap(layout.prefill_buffer_bytes!=0),has_draft(draft!=nullptr),
        read_ahead(layout.resident==layers && layout.codec_policy==CodecPolicy::phase && layout.ple_mapping_bytes),
        read_decode(read_ahead && layout.graph && layout.flash_packed_experts),
        packed_verify(packed_verification(layout)),mirror(layout.flash_prefill_split) {
#ifdef AE_CUDA
        if (draft) draft_embedding.reserve(std::min(Accelerator::draft_tile,layout.context)*width);
        if (layout.flash_ahead) ahead.history.reserve(layout.context);
#endif
        if (!gpu) {
            cpu=std::make_unique<ExpertGroup>(model,workers,layout.cpu_int8);
            recurrent.resize(36);
            attention.reserve(12);
            for (int i=0; i<12; ++i) attention.emplace_back(layout.context);
        }
    }

#ifdef AE_CUDA
    DraftPick next(int token,unsigned pos,unsigned row,DraftStep step=DraftStep::consume) {
        dense.embed({&token,1},draft_embedding,1);
        return gpu->draft(pos,row,draft_embedding,step);
    }

    // The accepted target rows are contiguous even when the final guess
    // was rejected. Repair only those RT keys and values.
    void repair(std::span<const int> tokens,unsigned pos) {
        if (packed_verify && !tokens.empty()) {
            dense.embed(tokens,draft_embedding,1);
            gpu->draft(pos,0,draft_embedding,DraftStep::repair);
        } else {
            for (unsigned i=0;i<tokens.size();++i) next(tokens[i],pos+i,i);
        }
    }

    // Process the last pair of each nonterminal tile as one row so its
    // arithmetic matches the catch-up call after a restored checkpoint.
    void prime(std::span<const int> ids,unsigned pos,unsigned n) {
        const auto pairs=n-1;
        for (unsigned row=0;row<pairs;row+=Accelerator::draft_tile) {
            const auto count=std::min(Accelerator::draft_tile,pairs-row);
            dense.embed(ids.subspan(pos+row+1,count),draft_embedding,1);
            gpu->draft(pos+row,row,draft_embedding,DraftStep::consume);
        }
        if (pos+n<ids.size()) next(ids[pos+n],pos+n-1,n-1);
    }

    bool stage(unsigned index,std::span<const int> ids,unsigned pos,Floats& residual,
               qwen::Completion& stats,Crew team,Profile* profile,auto stop,const Pause& pause={},
               unsigned split=0,Ngrams::Pipeline* reads=nullptr,std::pair<int,int> part={0,layers},
               const std::function<void()>* between=nullptr) {
        using Clock=std::chrono::steady_clock;
        const bool prefill=pos<stats.prompt_tokens;
        const auto started=profile || prefill ? Clock::now() : Clock::time_point{};
        const auto bytes=stats.expert_bytes;
        auto range=pipeline[index];
        if (split) {
            if (index) range.begin=int(split);
            else range.end=int(split);
        }
        const auto read_end=unsigned(range.end);
        range.begin=std::max(range.begin,part.first);
        range.end=std::min(range.end,part.second);
        const bool probe=pause && !index && !pos && ids.size()>=256;
        const unsigned rows=unsigned(ids.size())-pos;
        // A joining prompt keeps its exact row shape. Budget layer work
        // separately on each device, charging the first turn for PLE and
        // capture of the owner's initial graph.
        const unsigned stride=between ? std::clamp(6144u/rows,2u,12u) : 0;
        // A partial first tile can lend both GPUs to a complete decode
        // step. Its resume depth belongs only to the paused prefill.
        const auto first=std::max(unsigned(range.begin),prefill ? next_layer : 0u);
        unsigned yield_at=first ? first+stride : std::max(2u,stride/2);
        Ngrams::Pipeline early;
        for (unsigned i=first;i<unsigned(range.end);) {
            if (stop()) return false;
            // PLE row IDs depend only on the input tokens. Lend this
            // stage's own file readers to the gather during layer zero.
            if (!i && !prefill && !reads && read_decode && rows>=2 && rows<=3 &&
                range.end>=2) {
                const auto crew=(team.end ? team.end : workers.size())-team.begin;
                if (crew>1) {
                    reads=&early;
                    workers.split(team,crew-1,[&](Crew submit) {
                        i=gpu->layer(index,0,pos,residual,stats,submit,split);
                    },[&](Crew readers) {
                        DecodeTiming::Interval trace;
                        ple.gather(early.batch,ids,pos,stats,false,1,&workers,readers);
                        if (trace) std::fprintf(stderr,"ae.flash.gather.us,%u,%u,%u,%.2f\n",pos,rows,
                                                early.batch.count-early.batch.hits,trace.us());
                    });
                    continue;
                }
            }
            if (!i && !pos && reads && team.begin==0 && team.end>=2 && ids.size()>=1024 && range.end>=2) {
                // The other stages are idle in wave zero. Divide the cold
                // gather's mapping budget among their free readers.
                const auto helpers=std::min(4u,team.end-1);
                workers.split(team,helpers,[&](Crew submit) {
                    i=gpu->layer(index,0,0,residual,stats,submit,split);
                },[&](Crew readers) {
                    ple.gather(reads->batch,ids,0,stats,true,1,&workers,readers);
                });
                continue;
            }
            if (i==1) {
                DecodeTiming::Interval trace(!prefill && rows<=3);
                ple.apply(residual,dense,workers,ids,pos,stats,team,prefill,reads,packed_verify);
                if (trace) std::fprintf(stderr,"ae.flash.ple.us,%u,%.2f\n",pos,trace.us());
            }
            i=gpu->layer(index,i,pos,residual,stats,team,split);
            if (between && rows>=256 && i==yield_at && i+stride/4<unsigned(range.end)) {
                gpu->interleave_prefill(index,i,*between);
                yield_at+=stride;
            }
            // PLE has completed after layer two. Further polls align with
            // attention blocks and add no device work unless selected.
            if (probe && i<unsigned(range.end) && (i==2 || (i<=40 && i%4==0)) &&
                pause(unsigned(ids.size()),i)) {
                stats.reason="paused";
                break;
            }
            // The current PLE has retired. The submitting thread can walk
            // part of the next window while this layer's experts run.
            if (reads && !reads->next.empty() && i>=2 && i<read_end)
                ple.gather(reads->batch,reads->next,unsigned(ids.size()),stats,true,read_end-i);
        }
        if (has_draft && range.end==layers) last_row=unsigned(ids.size())-pos-1;
        if (prefill) {
            auto& costs=stats.prefill_relay.stage_ms;
            if (costs.empty()) costs.resize(pipeline.size());
            costs[index]+=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
        }
        if (profile) {
            auto& s=profile->stages[index];
            auto& time=pos>=profile->prompt ? s.decode : s.first.rows ? s.repeat : s.first;
            time.us+=std::chrono::duration<double,std::micro>(Clock::now()-started).count();
            if (stats.reason!="paused") time.rows+=unsigned(ids.size())-pos;
            time.expert_bytes+=stats.expert_bytes-bytes;
        }
        return stats.reason!="paused";
    }

    void discard(unsigned hits=2) {
        if (!ahead.pos) return;
        // A late discard retains the full source batch. An early one
        // replays only the confirmed prefix of its two- or three-row tape.
        const auto rows=ahead.source_rows;
        gpu->undo_front(ahead.pos-rows,rows,std::min(hits,rows-1));
        for (unsigned j=0;j<3;++j)
            std::copy_n(ahead.undo.data()+j*stack,stack,ple.cell(ahead.pos+j).begin());
        ahead.pos=0;
    }

    // The resident tail only submits GPU work. Lend its spare readers to
    // layer zero, where the front also gathers the next PLE rows.
    void parallel_decode(auto&& front,auto&& tail) {
        if (packed_verify) workers.split({},workers.size()-1,tail,front);
        else workers.partition(2,[&](unsigned i,Crew team) {
            if (i) front(team);
            else tail(team);
        });
    }

    // GPU 1 extends the draft while GPU 0 verifies the current front. On a
    // hit, GPU 0 resumes from its resident activation at the graph boundary.
    void wave(std::span<const int> ids,qwen::Completion& stats,bool reuse,float score,bool promoted) {
        const unsigned pos=position;
        const auto rows=unsigned(ids.size())-pos;
        auto live=[]{return false;};
        Floats residual;
        auto front=[&](Crew team) {
            if (reuse) residual.resize(3*stack);
            else {
                gpu->select_lane(0,ahead.guest,rows,pos);
                dense.embed(ids.last(rows),residual);
            }
            const int begin=reuse ? Accelerator::preview_layers : 0;
            stage(0,ids,pos,residual,stats,team,nullptr,live,{},0,nullptr,{begin,layers});
        };
        const bool propose=score>=ahead.floor;
        unsigned guesses=0;
        if (propose || promoted) parallel_decode(front,[&](Crew) {
            // A promoted branch skipped the serial RT call. Its confirmed
            // input still needs the true preceding target residual in KV.
            if (promoted) next(ids[pos],pos-1,last_row,DraftStep::repair);
            if (!propose) return;
            int token=ids.back();
            for (unsigned j=0;j<3;++j) {
                const auto guess=next(token,pos+rows-2+j,0,DraftStep::shadow);
                ++guesses;
                // Continue the prefix score used for the two ordinary
                // proposals. A weak chain never launches a target layer.
                score*=guess.upper;
                if (score<ahead.floor) break;
                token=ahead.tokens[j]=guess.token;
                if (j) ahead.drafts[j-1]=guess;
            }
        });
        else front({});
        auto& cost=stats.flash_ahead;
        cost.chains+=propose;
        cost.pair_chains+=propose && rows==2;
        cost.drafted+=guesses;

        auto tail=[&](Crew team) {
            gpu->select_lane(1,ahead.guest,rows,pos);
            stage(1,ids,pos,residual,stats,team,nullptr,live);
        };
        if (score<ahead.floor) return tail({});

        // Tentatively commit the source batch on GPU 0. Its journal and PLE
        // undo cells remain valid until the next real three input IDs arrive.
        qwen::Completion trial;
        trial.prompt_tokens=stats.prompt_tokens;
        parallel_decode([&](Crew team) {
            gpu->preview_front(pos,rows);
            ahead.source_rows=rows;
            ahead.pos=pos+rows;
            ahead.undo.resize(3*stack);
            for (unsigned j=0;j<3;++j)
                std::copy_n(ple.cell(ahead.pos+j).data(),stack,ahead.undo.data()+j*stack);
            ahead.history.assign(ids.begin(),ids.end());
            ahead.history.insert(ahead.history.end(),ahead.tokens.begin(),ahead.tokens.end());
            dense.embed(ahead.tokens,ahead.residual);
            stage(0,ahead.history,ahead.pos,ahead.residual,trial,team,nullptr,live,
                  {},0,nullptr,{0,cost.initial});
        },tail);
        ++cost.attempts;
        cost.pair_attempts+=rows==2;
        cost.layers+=trial.expert_layers;
        stats.expert_device_layers+=trial.expert_device_layers;
        stats.expert_layers+=trial.expert_layers;
        stats.row_reads+=trial.row_reads;
        stats.row_hits+=trial.row_hits;
    }

    // A promoted pair skips the serial RT interval. In that mode the front
    // can already be queued through the reuse boundary alongside the tail.
    void continue_preview(qwen::Completion& stats) {
        const auto first=stats.flash_ahead.initial;
        if (first==Accelerator::preview_layers) return;
        const auto before=stats.expert_layers;
        stage(0,ahead.history,ahead.pos,ahead.residual,stats,{},nullptr,[]{return false;},
              {},0,nullptr,{first,Accelerator::preview_layers});
        stats.flash_ahead.layers+=stats.expert_layers-before;
    }
#endif

    Floats attend(unsigned layer,const std::string& name,const Floats& x,unsigned pos) {
        if (full(layer)) return attention[layer/4].run(dense,workers,name,x,pos);
        return recurrent[layer-layer/4].run(dense,workers,name,x,pos);
    }

    Floats ffn(unsigned layer,std::span<const float> x,qwen::Completion& stats) {
        auto result=cpu->run(layer,x);
        stats.cpu_picks+=result.picks.size();
        ++stats.expert_misses;
        ++stats.expert_layers;
        return std::move(result.output);
    }
};

Backbone::Backbone(const Model& model,unsigned cores,const qwen::Plan& layout,const DraftPack* draft)
    :impl_(std::make_unique<Impl>(model,cores,layout,draft)) {}
Backbone::~Backbone()=default;

DraftPick Backbone::draft(int token,bool estimate) {
#ifdef AE_CUDA
    auto& s=*impl_;
    DecodeTiming::Interval trace;
    const auto proposal=s.next(token,s.position-1,s.last_row,estimate?DraftStep::estimate:DraftStep::first);
    // Retire a known miss on GPU 0 while GPU 1 computes the true second
    // proposal. Its RT state is independent of this front rollback.
    if (s.ahead.pos && (!proposal.extend() || s.ahead.tokens[1]!=proposal.token)) s.discard();
    if (trace) std::fprintf(stderr,"ae.flash.draft.us,%u,%.2f\n",s.position,trace.us());
    return proposal;
#else
    (void)token;
    (void)estimate;
    throw std::logic_error("Flash draft requires an active GPU draft pack");
#endif
}

#ifdef AE_CUDA
int Backbone::draft_follow(int proposal,float* upper) {
    auto& s=*impl_;
    DecodeTiming::Interval trace;
    const auto next=s.next(proposal,s.position,0,upper ? DraftStep::shadow : DraftStep::follow);
    if (upper) *upper=next.upper;
    if (trace) std::fprintf(stderr,"ae.flash.follow.us,%u,%.2f\n",s.position,trace.us());
    return next.token;
}

void Backbone::set_preview(bool enabled,float floor) {
    if (!enabled) impl_->discard();
    impl_->ahead.guest=false;
    impl_->ahead.floor=floor;
    impl_->gpu->set_preview(enabled);
}

bool Backbone::preview_survivor(DuetStep& step,unsigned capacity) {
    auto& s=*impl_;
    if (!s.gpu->fits_survivor()) return false;
    // Both stages have drained. Only the remaining lane owns the new
    // forecast, even if the last completed tail belonged to its partner.
    bind_peer(step.guest);
    s.position=step.position();
    s.ahead.history.reserve(capacity);
    set_preview(true);
    s.ahead.guest=step.guest;
    auto& stats=step.stats->flash_ahead;
    stats.initial=Accelerator::preview_gate;
    stats.depth=Accelerator::preview_layers;
    return true;
}

std::array<DraftPick,2> Backbone::preview_drafts(int token) const {
    const auto& p=impl_->ahead;
    if (p.pos && p.pos==impl_->position && p.tokens.front()==token)
        return p.drafts;
    return {};
}

void Backbone::discard_preview() { impl_->discard(); }
bool Backbone::can_draw() const { return impl_->gpu->can_draw(); }

int TargetRows::sample(unsigned row,Sampler& sampler) {
    if (!full.empty()) return sampler.sample(logits(row));
    if (keep) return sampler.try_ranked(prefix(row)).value();
    if (winners[row]<0) throw std::domain_error("invalid Flash verification score");
    if (draw.temperature) sampler.commit_draw();
    return winners[row];
}

DuetUsage Backbone::reserve_peer(unsigned capacity,unsigned prefill_rows,unsigned owner_rows) {
    return impl_->gpu->reserve_peer(capacity,prefill_rows,owner_rows);
}

void Backbone::resume_front(unsigned depth,unsigned loan_rows,const std::function<void()>& insert) {
    auto& s=*impl_;
    if (insert) s.gpu->interleave_prefill(0,depth,[&] {
        insert();
        bind_peer(false);
    },loan_rows);
    // The same first tile and turn marks are still live. A declined
    // admission resumes here too, without a save or a second embedding.
    s.position=s.last_row=s.resume_rows=0;
    s.next_layer=depth;
}

void Backbone::save_primary(unsigned position) {
    auto& s=*impl_;
    if (position!=s.position) throw std::logic_error("Flash primary prefix cursor mismatch");
    s.gpu->save_primary(s.last_row);
}

bool Backbone::fits_visitor(unsigned rows,unsigned position) const {
    return impl_->gpu->fits_visitor(rows,position);
}

void Backbone::bind_peer(bool guest) {
    auto& s=*impl_;
    s.gpu->select_lane(0,guest);
    s.gpu->select_lane(1,guest);
    s.ple.select(guest);
}

void Backbone::set_split(DuetStep& step,unsigned position,unsigned split) {
    if (step.split==split) return;
    // Enter or leave the paired range only after both stages retire.
    bind_peer(step.guest);
    impl_->gpu->commit_mirror(position,*step.stats,split ? split : step.split,split!=0);
    step.split=split;
}

void Backbone::select_peer(bool peer,unsigned restore) {
    auto& s=*impl_;
    s.gpu->select_peer(peer,restore!=0);
    if (peer) { s.ple.select(true); reset(); }
    else {
        s.ple.release_peer();
        s.position=s.resume_rows=restore;
        s.next_layer=s.last_row=0;
    }
}

void Backbone::duet_wave(DuetStep* front,DuetStep* tail,const std::function<void(int,int)>& consume) {
    auto& s=*impl_;
    using Clock=std::chrono::steady_clock;
    static const bool trace=[] {
        const auto* flag=std::getenv("AE_FLASH_WAVES");
        return flag && *flag=='1';
    }();
    const auto start=trace ? Clock::now() : Clock::time_point{};
    auto elapsed=[&] { return std::chrono::duration<double,std::micro>(Clock::now()-start).count(); };
    double front_us=0,tail_us=0;
    // The consumer can install the next proposal in tail before the
    // other GPU retires. Retain this step's cursor and width until commit.
    const unsigned rows=tail ? tail->rows : 0;
    const auto pos=tail ? tail->position() : 0;
    unsigned accepted=0;
    auto active=[]{return false;}; // Poll cancellation on the submitting thread at wave boundaries.
    auto begin=[&](Crew team) {
        auto& a=*front;
        s.gpu->select_lane(0,a.guest,a.rows,a.position());
        s.ple.select(a.guest);
        a.undo.resize((a.rows-1)*stack);
        for (unsigned j=1;j<a.rows;++j)
            std::copy_n(s.ple.cell(a.position()+j).data(),stack,a.undo.data()+(j-1)*stack);
        s.dense.embed(a.ids.last(a.rows),a.residual);
        s.stage(0,a.ids,a.position(),a.residual,*a.stats,team,nullptr,active,{},a.split);
        if (trace) front_us=elapsed();
    };
    auto end=[&](Crew team) {
        auto& b=*tail;
        s.gpu->select_lane(1,b.guest,rows,pos);
        s.stage(1,b.ids,pos,b.residual,*b.stats,team,nullptr,active,{},b.split);
        auto& targets=b.targets;
        targets.third=-1;
        if (rows>1) {
            s.gpu->pair_logits(targets,*b.sampler);
        } else {
            auto* winner=targets.full.empty() && !targets.keep ? targets.winners : nullptr;
            const auto scores=s.gpu->logits(1,winner,targets.prefix(0));
            if (!scores.empty()) std::copy(scores.begin(),scores.end(),targets.full.begin());
        }
        const int first=targets.sample(0,*b.sampler);
        accepted=rows>1 && first==b.ids[pos+1];
        const int bonus=accepted ? targets.sample(1,*b.sampler) : -1;
        if (rows==3 && accepted && bonus==b.ids[pos+2]) {
            targets.third=targets.sample(2,*b.sampler);
            ++accepted;
        }
        s.gpu->finish_lane(1,accepted,b.split);
        s.repair(b.ids.subspan(pos+1,accepted),pos);
        s.last_row=accepted;
        s.position=pos+1+s.last_row;
        // Sample, emit and run the next draft while GPU 0 processes the peer.
        // The next wave may immediately overwrite this final residual.
        consume(first,bonus);
        if (trace) tail_us=elapsed();
    };
    if (front && tail) s.parallel_decode(begin,end);
    else if (front) begin({});
    else end({});

    if (rows>1) {
        // The other request owns the most recently submitted front.
        // Rebind this lane before committing its GDN and index journals.
        s.gpu->select_lane(0,tail->guest,rows,pos,true);
        s.gpu->finish_lane(0,accepted,tail->split);
        if (accepted+1<rows) {
            s.ple.select(tail->guest);
            for (unsigned j=accepted+1;j<rows;++j)
                std::copy_n(tail->undo.data()+(j-1)*stack,stack,s.ple.cell(pos+j).data());
        }
    }
    if (trace) {
        const auto cut=[&](DuetStep* lane) {
            return !lane ? 0u : lane->split ? lane->split : unsigned(s.pipeline.front().end);
        };
        std::fprintf(stderr,"ae.flash.duet.us,%u,%u,%u,%u,%.2f,%.2f,%.2f\n",
                     cut(front),cut(tail),front ? front->rows : 0u,rows,front_us,tail_us,elapsed());
    }
}

std::pair<int,int> Backbone::verify(std::span<const int> both,qwen::Completion& stats,
                                   const qwen::Callbacks& cb,TargetRows& rows,Sampler& sampler,Profile* profile,
                                   float preview_score,bool promoted) {
    if (!rows.full.empty() && rows.full.size()!=2*vocabulary)
        throw std::invalid_argument("Flash pair sampling requires two full vocabulary rows");
    auto& s=*impl_;
    const auto pos=s.position;
    const bool three=both.size()==std::size_t(pos)+3;
    const auto proposal=both[pos+1];
    rows.third=-1;
    DecodeTiming::Interval trace;
    const bool reuse=s.ahead.pos && s.ahead.pos==pos && three &&
                     std::ranges::equal(s.ahead.tokens,both.last(3));
    if (!reuse) s.discard();
    // All rows write their KV at the natural cursor. A rejected suffix
    // is unreachable and will be overwritten. PLE alone wraps in place.
    const auto cell=s.ple.cell(pos+1);
    std::array<float,stack> saved,next;
    if (reuse) {
        std::copy_n(s.ahead.undo.data()+stack,stack,saved.begin());
        std::copy_n(s.ahead.undo.data()+2*stack,stack,next.begin());
        s.ahead.pos=0;
        ++stats.flash_ahead.reused;
        stats.flash_ahead.pair_reused+=s.ahead.source_rows==2;
        if (promoted) {
            ++stats.flash_ahead.promoted;
            stats.flash_ahead.drafted-=2; // Both picks are already in ordinary drafts.
        }
    } else {
        std::copy(cell.begin(),cell.end(),saved.begin());
        if (three) std::copy_n(s.ple.cell(pos+2).data(),stack,next.begin());
    }
    if (preview_score>=s.ahead.floor || reuse) s.wave(both,stats,reuse,preview_score,promoted);
    else {
        s.gpu->start_pair(pos,three);
        forward(both,three ? 3 : 2,false,stats,cb,profile);
        if (!stats.reason.empty()) {
            s.gpu->finish_pair(false);
            return {-1,-1};
        }
    }
    const auto trunk=trace.us();
    s.gpu->pair_logits(rows,sampler);
    const int first=rows.sample(0,sampler);
    // Only a match makes row 1 a valid continuation of the target. On
    // rejection its random variate still belongs to the next target step.
    const bool accepted=first==proposal;
    const int bonus=accepted ? rows.sample(1,sampler) : -1;
    const bool second=three && accepted && bonus==both[pos+2];
    if (second) rows.third=rows.sample(2,sampler);
    const unsigned hits=unsigned(accepted)+unsigned(second);
    if (s.ahead.pos) {
        s.gpu->finish_lane(1,hits,0);
        // Only a full hit has a bonus at the forecast position.
        if ((three ? rows.third : bonus)==s.ahead.tokens.front()) s.continue_preview(stats);
        else {
            ++stats.flash_ahead.early;
            s.discard(hits);
        }
    } else s.gpu->finish_pair(hits);
    const auto head=trace.us();
    s.position=pos+1+hits;
    s.last_row=hits;
    if (!accepted) std::copy(saved.begin(),saved.end(),cell.begin());
    if (three && !second) std::copy(next.begin(),next.end(),s.ple.cell(pos+2).begin());
    if (!accepted || (three && !second)) ++stats.repaired;
    // Replace tentative RT KV with the committed target residuals.
    s.repair(both.subspan(pos+1,hits),pos);
    if (trace) std::fprintf(stderr,"ae.flash.pair.us,%u,%d,%.2f,%.2f,%.2f\n",
                            pos,accepted,trunk,head,trace.us());
    if (trace) std::fprintf(stderr,"ae.flash.accept,%u,%u,%u\n",pos,three ? 3u : 2u,hits);
    return {first,bonus};
}

std::byte* Backbone::checkpoint(std::byte* host,unsigned position,CheckpointOp op,unsigned completed,CheckpointRows rows) {
    auto& s=*impl_;
    if (rows.stage<=0) s.ple.checkpoint(host,op,rows);
    // Only the last stage owns the draft residual. Earlier stages may
    // retire this tile while that stage is processing its predecessor.
    const unsigned last=rows.stage<0 || unsigned(rows.stage)+1==s.pipeline.size() ? s.last_row : 0;
    host=s.gpu->checkpoint(host,position,op,completed,last,rows);
    if (op==CheckpointOp::restore) {
        s.position=completed==layers ? position : 0;
        s.last_row=0;
        s.next_layer=completed==layers ? 0 : completed;
        s.resume_rows=position;
    }
    return host;
}
#endif

void Backbone::reset() {
    // With position reset to zero, the causal mask cannot address stale
    // K/V entries. Only recurrent and convolution histories need clearing.
    auto& s=*impl_;
    s.position=s.next_layer=0;
    s.ple.reset();
    for (auto& block:s.recurrent) {
        std::ranges::fill(block.taps,0.f);
        std::ranges::fill(block.memory,0.f);
    }
#ifdef AE_CUDA
    if (s.gpu) s.gpu->reset();
#endif
}

Floats Backbone::prefill(std::span<const int> ids,unsigned window,
                         qwen::Completion& stats,const qwen::Callbacks& cb,Profile* profile,
                         const Pause& pause,std::span<RankedToken> ranked,std::span<PrefixMark> marks,
                         const Turn* between,unsigned tail_cut) {
    const auto size=unsigned(ids.size());
    auto& s=*impl_;
    const auto prefix=s.position;
    if (prefix>=size) throw std::logic_error("Flash prefill needs at least one new token");
    PrefillTiles batch(prefix,size,window,s.next_layer ? s.resume_rows : tail_cut,marks);
    auto committed=[&](unsigned pos,unsigned rows) {
        stats.note_prefill(rows);
        if (cb.on_prefill) cb.on_prefill(size,stats.cached_tokens,pos);
    };
#ifdef AE_CUDA
    auto capture=[&](unsigned pos,int step=-1,bool mirrored=false) {
        for (auto& mark:marks) if (mark.position==pos)
            mark.next=checkpoint(mark.next,pos,CheckpointOp::save,layers,{0,0,true,step,mirrored});
    };
    const auto stages=unsigned(s.pipeline.size());
    if (prefix && s.has_draft) s.next(ids[prefix],prefix-1,s.last_row);
    if (s.overlap && size-prefix>window) {
        // Wave k runs tile k on the first stage, tile k-1 on the second,
        // and so on. Only a retired tile can be reused by a later wave.
        // Start a slower rear stage before the first full window has
        // crossed the front. Preserve profiling and partial-layer tiles.
        if (!prefix && !profile && !s.next_layer && stages==2 && s.pipeline.front().iq_prefill &&
            s.pipeline.front().sm>=80 && s.pipeline.back().sm==70) batch.prime_rear();
        bool mirrored=s.mirror && !prefix && !profile && s.next_layer<s.mirror;
        // A short final window can finish the replicated layers while the
        // second card processes the last full window. Move the usual handoff
        // up to their common boundary, without changing any tile width.
        const int hot=s.pipeline.front().end;
        const auto tail=(size-prefix)%window;
        const auto drain=(size-prefix)/window+(batch.lead!=0);
        const bool early=mirrored && s.read_ahead && tail && 4*tail<=3*window &&
                         batch.rows(batch.start(drain))>=512 && s.gpu->same_architecture();
        const int front=std::max(2u,s.mirror*(hot-s.mirror)/(layers-s.mirror));
        auto tiles=batch.count();
        std::vector<Floats> buffers(stages);
        Ngrams::Pipeline reads;
        const bool early_guest=between && !s.ple.guest();
        std::vector<Byte> short_rows;
        std::vector<qwen::Completion> local(stages);
        for (auto& work:local) work.prompt_tokens=size;
        std::atomic<bool> stopped{false};
        auto resume_owner=[&] {
            const auto cursor=s.position;
            const auto start=std::chrono::steady_clock::now();
            // Preserve partially gathered rows and their offsets across
            // a decode. Only the other lane's three rows need fresh space.
            if (early_guest) s.ple.swap_rows(short_rows);
            if (!(*between)()) between=nullptr;
            if (early_guest) s.ple.swap_rows(short_rows);
            s.position=cursor;
            stats.scheduler_ms+=std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now()-start).count();
        };
        for (unsigned wave=0;wave<tiles+stages-1;++wave) {
            const auto first=wave>=tiles ? wave+1-tiles : 0u;
            const auto end=std::min(wave+1,stages);
            const bool move=early && wave==drain && wave<tiles;
            struct Band {
                int begin,end;
                int at(int k,int parts) const { return begin+(end-begin)*k/parts; }
            };
            auto replica=[&](unsigned step) { return mirrored && (!move || step); };
            auto band=[&](unsigned step,bool before) {
                int lo=s.pipeline[step].begin,hi=s.pipeline[step].end;
                if (replica(step)) (step ? lo : hi)=int(s.mirror);
                if (move) (before ? hi : lo)=step ? hot : front;
                if (!wave && early_guest) lo=std::max(lo,int(s.next_layer));
                return Band{lo,hi};
            };
            auto run=[&](unsigned j,Crew crew,bool before,int pass,int parts) {
                const auto step=first+j, tile=wave-step, pos=batch.start(tile);
                // During the crossing wave the two tiles have different
                // owners. The second card keeps the old map until it retires.
                const auto span=band(step,before);
                const int start=span.at(pass,parts);
                const auto n=batch.rows(pos);
                auto& residual=buffers[tile%stages];
                if (!step && (!start || (!wave && !pass && s.next_layer))) {
                    // A restored first stage owns the residual until its
                    // outgoing copy. Reserve the host hand-off only.
                    if (s.next_layer) residual.resize(n*stack);
                    else s.dense.embed(ids.subspan(pos,n),residual);
                }
                auto& work=local[step];
                const auto prior=work.expert_layers, iq=work.prefill_experts.flash_iq;
                auto* reader=!step && s.read_ahead && !profile ? &reads : nullptr;
                if (reader && (!start || (!wave && !pass && s.next_layer))) {
                    const auto following=tile+1<tiles ? batch.rows(pos+n) : 0;
                    reads.next=(!between || early_guest) && following>=1024 ?
                        ids.first(pos+n+following) : std::span<const int>{};
                }
                const bool ready=s.stage(step,ids.first(pos+n),pos,residual,work,crew,profile,[&] {
                    if (!j && cb.cancelled && cb.cancelled()) stopped=true;
                    return stopped.load(std::memory_order_relaxed);
                },pause,replica(step) ? s.mirror : 0,reader,{start,span.at(pass+1,parts)});
                if (ready && !before && pass+1==parts) {
                    if (s.has_draft && step+1==stages) s.prime(ids,pos,n);
                    capture(pos+n,int(step),replica(step));
                }
                work.prefill_experts.fp32+=(work.expert_layers-prior)*n-(work.prefill_experts.flash_iq-iq);
            };
            // Bound the owner's wait by splitting a wave along layers, never
            // along token rows. Park both live residuals before borrowing either
            // GPU. The PLE and the first two layers always retire together.
            auto execute=[&](bool before) {
                int parts=1;
                if (between) {
                    int peak=0,limit=12;
                    for (auto i=first;i<end;++i) {
                        const auto [lo,hi]=band(i,before);
                        const int n=int(batch.rows(batch.start(wave-i)));
                        limit=std::min(limit,(hi-lo)/(lo ? 1 : 2));
                        peak=std::max(peak,n*(hi-lo));
                    }
                    // Keep a cold owner's two stages running together long
                    // enough to absorb unequal attention and recurrent layers.
                    const int budget=early_guest ? 24576 : 8192;
                    parts=std::max(1,std::min(limit,(peak+budget-1)/budget));
                }
                for (int p=0;p<parts && !stopped;++p) {
                    s.workers.partition(end-first,[&](unsigned j,Crew crew){run(j,crew,before,p,parts);});
                    if (stopped || p+1==parts) break;
                    if (!between) continue;
                    auto depth=[&](unsigned i) {
                        return unsigned(band(i,before).at(p+1,parts));
                    };
                    s.gpu->interleave_prefill(first,depth(first),[&] {
                        if (first+1<end) s.gpu->interleave_prefill(first+1,depth(first+1),resume_owner);
                        else resume_owner();
                    });
                }
            };
            if (move) {
                execute(true);
                if (!stopped) s.gpu->commit_mirror(batch.start(wave),stats);
            }
            if (!stopped) execute(false);
            if (move) mirrored=false;
            if (stopped) {
                stats.reason="cancelled";
                break;
            }
            if (local.front().reason=="paused") {
                stats.reason="paused";
                break;
            }
            if (!wave) s.next_layer=0;
            if (end==stages) {
                const auto n=batch.rows(s.position);
                s.position+=n;
                committed(s.position,n);
            }
            if (between && wave+1<tiles+stages-1) resume_owner();
            // Stop admitting tiles, then drain every in-flight residual.
            // At the next hand-off all stages share the same KV cursor.
            if (pause && wave+1<tiles && (!batch.lead || wave) && pause(batch.start(wave+1),layers)) {
                tiles=wave+1;
                stats.reason="paused";
            }
        }
        stats.prefill_relay.stage_ms.resize(stages);
        for (const auto& stage:local) {
            stats.expert_bytes+=stage.expert_bytes;
            stats.expert_host_hits+=stage.expert_host_hits;
            stats.host_experts.accumulate(stage.host_experts);
            stats.expert_layers+=stage.expert_layers;
            stats.expert_device_layers+=stage.expert_device_layers;
            stats.expert_misses+=stage.expert_misses;
            stats.prefill_experts.fp32+=stage.prefill_experts.fp32;
            stats.prefill_experts.flash_iq+=stage.prefill_experts.flash_iq;
            stats.flash_iq_down_rows+=stage.flash_iq_down_rows;
            stats.prefill_dense.fp32+=stage.prefill_dense.fp32;
            stats.prefill_dense.f16x2+=stage.prefill_dense.f16x2;
            stats.prefill_dense.q8_digits+=stage.prefill_dense.q8_digits;
            stats.prefill_dense.q8_block32+=stage.prefill_dense.q8_block32;
            stats.row_reads+=stage.row_reads;
            stats.prefill_relay.ple_read_ms+=stage.prefill_relay.ple_read_ms;
            stats.row_hits+=stage.row_hits;
            for (unsigned i=0;i<stage.prefill_relay.stage_ms.size();++i)
                stats.prefill_relay.stage_ms[i]+=stage.prefill_relay.stage_ms[i];
        }
        if (mirrored && s.position && stats.reason!="cancelled") s.gpu->commit_mirror(s.position,stats);
        if (!stats.reason.empty()) return {};
        return s.gpu->logits(size-batch.start(tiles-1),nullptr,ranked);
    }
#endif
    std::vector<float> scores;
    for (unsigned pos=prefix;pos<size;) {
        const auto n=batch.rows(pos);
        pos+=n;
        // Charge only completed layer rows, including partial tiles that
        // are handed off or cancelled before the first committed token.
        const auto before=stats.expert_layers, iq=stats.prefill_experts.flash_iq;
        scores=forward(ids.first(pos),n,pos==size,stats,cb,profile,pause,nullptr,ranked,between);
        stats.prefill_experts.fp32+=(stats.expert_layers-before)*n-(stats.prefill_experts.flash_iq-iq);
        if (!stats.reason.empty()) break;
#ifdef AE_CUDA
        if (s.has_draft) s.prime(ids,pos-n,n);
        capture(pos);
#endif
        committed(pos,n);
        if (pos<size && pause && pause(pos,layers)) {
            stats.reason="paused";
            break;
        }
    }
    return scores;
}

Floats Backbone::forward(std::span<const int> history,unsigned n,bool logits,qwen::Completion& stats,
                         const qwen::Callbacks& callbacks,Profile* profile,const Pause& pause,int* greedy,
                         std::span<RankedToken> ranked,const Turn* between) {
    auto& s=*impl_;
    const auto pos=s.position;
    if (history.size()!=pos+n) throw std::logic_error("Flash cursor mismatch");
    Floats residual;
    // A resumed first tile already has its live residual on the device.
    if (!s.next_layer || pos>=stats.prompt_tokens) s.dense.embed(history.last(n),residual);
    else if (s.pipeline.size()>1) residual.resize(n*stack);
    auto stop=[&]{return callbacks.cancelled && callbacks.cancelled();};
#ifdef AE_CUDA
    if (s.gpu) {
        unsigned step=0;
        if (between) {
            const std::function<void()> advance=[&] {
                if (!between) return;
                const auto start=std::chrono::steady_clock::now();
                if (!(*between)()) between=nullptr;
                s.position=pos;
                stats.scheduler_ms+=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count();
            };
            for (;step<s.pipeline.size();++step) {
                const auto previous=stats.scheduler_ms;
                if (!s.stage(step,history,pos,residual,stats,{},profile,stop,{},0,nullptr,{0,layers},
                             between ? &advance : nullptr)) {
                    stats.reason="cancelled";
                    return {};
                }
                stats.prefill_relay.stage_ms[step]-=stats.scheduler_ms-previous;
                if (!step) advance(); // The full activation is now in the host residual.
            }
        } else for (;step<s.pipeline.size();++step) {
            if (!s.stage(step,history,pos,residual,stats,{},profile,stop,pause)) {
                if (stats.reason.empty()) stats.reason="cancelled";
                return {};
            }
        }
        s.next_layer=0;
        s.position+=n;
        return logits ? s.gpu->logits(n,greedy,ranked) : Floats{};
    }
#else
    (void)profile;
    (void)greedy;
    (void)ranked;
    (void)pause;
#endif
    for (unsigned i=0; i<layers; ++i) {
        if (stop()) {
            stats.reason="cancelled";
            return {};
        }
        if (i==1) s.ple.apply(residual,s.dense,s.workers,history,pos,stats,{},pos<stats.prompt_tokens);
        const auto p="blk."+std::to_string(i)+".";
        auto att=read_hc(s.dense,p+"hc_attn",residual);
        write_hc(residual,att.inject,s.attend(i,p,att.x,pos));
        note_projections(stats,pos,n,i,i+1);

        auto mix=read_hc(s.dense,p+"hc_ffn",residual);
        write_hc(residual,mix.inject,s.ffn(i,mix.x,stats));
    }
    s.position+=n;
    if (!logits) return {};
    Floats last(residual.end()-stack,residual.end());
    auto head_input=read_hc(s.dense,"output_hc",std::move(last),true);
    return s.dense.project("output",head_input.x,width,vocabulary);
}
} // namespace ae::flash::detail
