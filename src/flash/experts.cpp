#include "experts.hpp"
#include "matrix.hpp"
#include "matrix_int8.hpp"
#include "device.hpp"
#include "core/binary_file.hpp"
#include "planner/inspect.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace ae::flash {
namespace {
using namespace detail;
using Clock=std::chrono::steady_clock;

double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

// The primary shard holds the complete FFN bank. Keep only one compressed
// projection at a time, including on layers with 512 possible experts.
struct Reader {
    const Container& part;
    BinaryFile file;
    std::vector<Byte> buffer;
    double read_ms=0;
    std::uint64_t bytes=0;

    Reader(const Container& c):part(c),file(c.path) {}

    const Byte* slice(const Tensor& t, unsigned index=0, unsigned count=1) {
        const auto size=t.bytes/count;
        if (buffer.size()<size) buffer.resize(size);
        const auto start=Clock::now();
        file.read(t.offset+index*size,buffer.data(),size);
        read_ms+=since(start);
        bytes+=size;
        return buffer.data();
    }
};

const Tensor& require(const Container& part, const std::string& name,
                      std::vector<std::uint64_t> shape) {
    const auto& t=part.at(name);
    if (t.dims!=shape) throw std::invalid_argument(name+": unexpected Flash shape");
    return t;
}

void project(Reader& reader, const Tensor& t, unsigned expert, unsigned rows,
             const float* x, float* y,const PackedInput* packed=nullptr) {
    const auto& c=codec(t);
    const auto cols=unsigned(t.dims[0]), out=unsigned(t.dims[1]);
    if (cols%c.width) throw std::invalid_argument(t.name+": unaligned compressed row");
    const auto* p=reader.slice(t,expert,t.dims.size()==2 ? 1 : experts);
    const Projection projection{c,cols,out,p};
    if (packed && int8_codec(c)) rows_int8(projection,0,out,*packed,y);
    else projection.rows(0,out,rows,x,y);
}

Floats route_logits(Reader& reader, const Tensor& t, std::span<const float> x) {
    if (t.type!="BF16") throw std::invalid_argument(t.name+": expected BF16");
    const auto* p=reader.slice(t);
    const auto cols=unsigned(t.bytes/(2*width));
    Floats logits(x.size()/width*cols);
    Projection{bf16,width,cols,p}.rows(0,cols,unsigned(x.size()/width),x.data(),logits.data());
    return logits;
}

void rank_experts(float* logits,float total,Pick* picks) {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    static const bool simd=cpu::supports_avx2();
    if (simd && std::isfinite(total)) return rank_experts_avx2(logits,total,picks);
#endif
    for (unsigned i=0; i<experts; ++i) logits[i]/=total;
    // Compare rounded probabilities. Visiting IDs in order keeps the
    // smaller ID first on ties, including ties introduced by division.
    for (unsigned i=0;i<experts;++i) {
        const auto p=logits[i];
        if (i>=active && p<=picks[active-1].weight) continue;
        auto j=std::min(i,active-1);
        while (j && p>picks[j-1].weight) {
            picks[j]=picks[j-1];
            --j;
        }
        picks[j]={i,p};
    }
}

} // namespace

void detail::select(float* logits, Pick* picks) {
    // Independent maxima vectorize without changing the ordered softmax sum.
    float peaks[8];
    std::copy_n(logits,8,peaks);
    for (unsigned i=8;i<experts;i+=8)
        for (unsigned j=0;j<8;++j) peaks[j]=std::max(peaks[j],logits[i+j]);
    const float peak=*std::max_element(peaks,peaks+8);
    // Issue independent exponentials together. Preserve the host exp and
    // the original left-to-right accumulation, including both divisions.
    float total=0;
    for (unsigned i=0;i<experts;i+=8) {
        for (unsigned j=0;j<8;++j) logits[i+j]=std::exp(logits[i+j]-peak);
        for (unsigned j=0;j<8;++j) total+=logits[i+j];
    }
    rank_experts(logits,total,picks);
    float sum=0;
    for (unsigned i=0; i<active; ++i) sum+=picks[i].weight;
    for (unsigned i=0; i<active; ++i) picks[i].weight/=sum;
}

namespace {
struct Bank {
    const Tensor &gate, &up, &down;
    Bank(const Container& part, const std::string& prefix, bool shared):
        gate(weight(part,prefix+"gate",shared,width,hidden)),
        up(weight(part,prefix+"up",shared,width,hidden)),
        down(weight(part,prefix+"down",shared,hidden,width)) {}

    static const Tensor& weight(const Container& part, const std::string& name, bool shared,
                                unsigned in, unsigned out) {
        if (shared) return require(part,name+"_shexp.weight",{in,out});
        return require(part,name+"_exps.weight",{in,out,experts});
    }
};

struct Workspace {
    Floats gate, up;
    Workspace(unsigned rows):gate(rows*hidden),up(rows*hidden) {}

    void run(Reader& reader,const Bank& bank,unsigned id,unsigned rows,const float* x,float* y,
             bool cpu_int8) {
        {
            // Gate and Up see the same rows even when their weight encodings differ.
            // Keep the packed buffer private to this worker and this expert job.
            const auto packed=cpu_int8 && (int8_codec(codec(bank.gate)) || int8_codec(codec(bank.up)))
                ? pack_int8(x,width,rows) : std::nullopt;
            const auto* input=packed ? &*packed : nullptr;
            project(reader,bank.gate,id,rows,x,gate.data(),input);
            project(reader,bank.up,id,rows,x,up.data(),input);
        }
        for (unsigned i=0; i<rows*hidden; ++i) gate[i]=gate[i]*sigmoid(gate[i])*up[i];
        const auto packed=cpu_int8 && int8_codec(codec(bank.down))
            ? pack_int8(gate.data(),hidden,rows) : std::nullopt;
        project(reader,bank.down,id,rows,gate.data(),y,packed ? &*packed : nullptr);
    }
};

std::string prefix(unsigned layer) { return "blk."+std::to_string(layer)+".ffn_"; }

// Benchmark inputs are real embedding rows, RMS-normalized for a range close
// to FFN input. No hidden state or latency is inferred for the attention path.
Floats sample(const Model& model, unsigned rows) {
    Reader reader(model.owner("token_embd.weight"));
    const auto& t=require(reader.part,"token_embd.weight",{width,248320});
    const auto& c=codec(t);
    Floats out(rows*width);
    for (unsigned i=0; i<rows; ++i) {
        const unsigned id=1234+i*997;
        auto* x=out.data()+i*width;
        expand(c,reader.slice(t,id,248320),width,x);
        const float inv=1.f/std::sqrt(dot(x,x,width)/width+1.e-6f);
        for (unsigned j=0; j<width; ++j) x[j]*=inv;
    }
    return out;
}
} // namespace

struct detail::ExpertGroup::Lane {
    Reader io;
    Workspace work{max_rows};
    Floats inputs, outputs;

    explicit Lane(const Container& part):io(part),inputs(max_rows*width),outputs(max_rows*width) {}
};

detail::ExpertGroup::ExpertGroup(const Model& model,Workers& workers,bool cpu_int8)
    :part_(model.owner("blk.0.ffn_gate_inp.weight")),workers_(workers),cpu_int8_(cpu_int8) {
    if (cpu_int8_ && !int8_supported())
        throw std::invalid_argument("Flash CPU INT8 requires AVX2, FMA and F16C");
    if (part_.meta.at("general.architecture")!="qwen4exp" ||
        part_.meta.at("qwen4exp.expert_used_count")!="10")
        throw std::invalid_argument("expected Flash Next 512x10 GGUF");
    for (unsigned i=0; i<workers.size(); ++i) lanes_.push_back(std::make_unique<Lane>(part_));
}
detail::ExpertGroup::~ExpertGroup() = default;

Result detail::ExpertGroup::run(unsigned layer, std::span<const float> x) {
    if (layer>=layers || x.empty() || x.size()%width || x.size()>max_rows*width)
        throw std::invalid_argument("Flash needs layer 0..47 and 1..16 rows of 2560 floats");
    const unsigned rows=unsigned(x.size()/width);
    const auto name=prefix(layer);
    const Bank routed(part_,name,false), shared(part_,name,true);
    for (auto& lane:lanes_) {
        lane->io.bytes=0;
        lane->io.read_ms=0;
    }
    auto& reader=lanes_.front()->io;
    Result r;
    r.picks.resize(rows*active);
    r.output.resize(x.size());

    auto start=Clock::now();
    auto scores=route_logits(reader,require(part_,name+"gate_inp.weight",{width,experts}),x);
    auto gains=route_logits(reader,require(part_,name+"gate_inp_shexp.weight",{width}),x);
    std::array<std::vector<unsigned>,experts> groups;
    for (unsigned i=0; i<rows; ++i) {
        select(scores.data()+i*experts,r.picks.data()+i*active);
        for (unsigned rank=0; rank<active; ++rank) {
            const unsigned pick=i*active+rank;
            groups[r.picks[pick].expert].push_back(pick);
        }
    }
    std::array<unsigned,experts> ids;
    for (unsigned i=0; i<experts; ++i) if (!groups[i].empty()) ids[r.unique_experts++]=i;
    r.router_ms=since(start);
    r.router_bytes=reader.bytes;

    start=Clock::now();
    Floats by_pick(x.size()*active), shared_output(x.size());
    // A shared expert needs every row. Start it before smaller routed jobs
    // so a separate serial phase cannot keep the other workers idle.
    workers_.jobs(1+r.unique_experts,[&](unsigned worker,unsigned job){
        auto& lane=*lanes_[worker];
        if (!job) {
            const auto begin=Clock::now();
            const auto before=lane.io.bytes;
            lane.work.run(lane.io,shared,0,rows,x.data(),shared_output.data(),cpu_int8_);
            r.shared_ms=since(begin);
            r.shared_bytes=lane.io.bytes-before;
            return;
        }
        const auto id=ids[job-1];
        const auto& picks=groups[id];
        const auto n=unsigned(picks.size());
        for (unsigned i=0; i<n; ++i)
            std::copy_n(x.data()+picks[i]/active*width,width,lane.inputs.data()+i*width);
        lane.work.run(lane.io,routed,id,n,lane.inputs.data(),lane.outputs.data(),cpu_int8_);
        for (unsigned i=0; i<n; ++i)
            std::copy_n(lane.outputs.data()+i*width,width,by_pick.data()+picks[i]*width);
    });
    // File ordering and expert grouping must not change the reduction order.
    for (unsigned p=0; p<r.picks.size(); ++p)
        for (unsigned j=0; j<width; ++j)
            r.output[p/active*width+j]+=r.picks[p].weight*by_pick[p*width+j];
    r.routed_ms=since(start)-(workers_.size()==1 ? r.shared_ms : 0);
    for (const auto& lane:lanes_) r.routed_bytes+=lane->io.bytes;
    r.routed_bytes-=r.router_bytes+r.shared_bytes;
    for (unsigned i=0; i<rows; ++i) {
        const float gain=sigmoid(gains[i]);
        for (unsigned j=0; j<width; ++j) r.output[i*width+j]+=gain*shared_output[i*width+j];
    }
    for (const auto& lane:lanes_) r.read_ms+=lane->io.read_ms;
    return r;
}

Result ffn(const Model& model, unsigned layer, std::span<const float> x) {
    Workers workers(1);
    return detail::ExpertGroup(model,workers).run(layer,x);
}

std::string bench(const Model& model, unsigned layer, unsigned rows) {
    if (!rows || rows>max_rows) throw std::invalid_argument("Flash bench needs 1..16 rows");
    auto x=sample(model,rows);
    const auto start=Clock::now();
    const auto r=ffn(model,layer,x);
    const auto total=since(start);
    const auto p=prefix(layer);
    double square=0;
    for (auto v:r.output) square+=double(v)*v;
    if (!std::isfinite(square)) throw std::runtime_error("nonfinite Flash FFN output");
    std::ostringstream out;
    out<<R"({"path":"flash_ffn_cpu","input":"rms_embedding","layer":)"<<layer
       <<R"(,"rows":)"<<rows<<R"(,"gate":)"<<quote(model.find(p+"gate_exps.weight").type)
       <<R"(,"up":)"<<quote(model.find(p+"up_exps.weight").type)
       <<R"(,"down":)"<<quote(model.find(p+"down_exps.weight").type)
       <<R"(,"picks":)"<<r.picks.size()<<R"(,"unique_experts":)"<<r.unique_experts
       <<R"(,"routed_bytes":)"<<r.routed_bytes
       <<R"(,"avoided_bytes":)"<<r.routed_bytes/r.unique_experts*(r.picks.size()-r.unique_experts)
       <<R"(,"shared_bytes":)"<<r.shared_bytes<<R"(,"router_bytes":)"<<r.router_bytes
       <<R"(,"read_ms":)"<<r.read_ms<<R"(,"router_ms":)"<<r.router_ms
       <<R"(,"routed_ms":)"<<r.routed_ms<<R"(,"shared_ms":)"<<r.shared_ms
       <<R"(,"ffn_ms":)"<<total<<R"(,"rms":)"<<std::sqrt(square/r.output.size())
       <<R"(,"expert_ids":[)";
    for (unsigned i=0; i<r.picks.size(); ++i) out<<(i?",":"")<<r.picks[i].expert;
    return out.str()+"]}";
}
} // namespace ae::flash
