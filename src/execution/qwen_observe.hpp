#pragma once

// Research-only instrumentation; no public engine option or CUDA dispatch
// policy. Compile the hooks with AE_QWEN_OBSERVE. Trace sizes are bounded by
// the requested positions, never by the length of a model's tensor bank.
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#ifdef AE_QWEN_OBSERVE
#include "core/worker_timing.hpp"
#endif

namespace ae::qwen::observe {
inline constexpr std::string_view schema="ae.qwen.observe.v1";
inline constexpr std::size_t max_positions=8, sample_count=64, layer_count=40;
inline constexpr std::size_t replay_max_groups=1024;
inline void validate_replay_request(int layer,std::span<const std::size_t> positions,unsigned window) {
    if (layer==-1) return;
    if (layer<0 || layer>=int(layer_count) || layer%4!=3 || positions.size()!=1 ||
        positions.front()<2051 || positions.front()>=replay_max_groups*4 || !window || window>16)
        throw std::invalid_argument("QSA replay requires one sparse position 2051..4095, QSA layer and window 1..16");
}

// Little-endian bytes, even on another host. A fingerprint is a diagnostic
// for exact inequality, not a cryptographic identity or proof of equality.
inline constexpr std::uint64_t hash_seed=14695981039346656037ull;
inline std::uint64_t hash_word(std::uint64_t h,std::uint32_t word) {
    for (int byte=0;byte<4;++byte) {
        h^=(word>>(8*byte))&255u;
        h*=1099511628211ull;
    }
    return h;
}
inline void hex_hash(std::ostream& out,std::uint64_t h) {
    const auto flags=out.flags();
    const auto fill=out.fill('0');
    out<<'"'<<std::hex<<std::setw(16)<<h<<'"';
    out.flags(flags); out.fill(fill);
}
inline void number(std::ostream& out,double x) {
    if (std::isfinite(x)) out<<std::setprecision(std::numeric_limits<double>::max_digits10)<<x;
    else out<<"null";
}
struct Cutoff {
    int kept_id=-1,rejected_id=-1;
    float kept=0,rejected=0;
};
// The scores refer to logical groups in the live prefix, and selected IDs
// are chronological, not score ranks. Ties favor the smaller logical ID.
inline Cutoff cutoff(std::span<const float> scores,std::span<const int> selected) {
    Cutoff result{};
    if (selected.empty()) return result;
    if (!std::is_sorted(selected.begin(),selected.end()) ||
        std::adjacent_find(selected.begin(),selected.end())!=selected.end() ||
        selected.front()<0 || std::size_t(selected.back())>=scores.size())
        throw std::invalid_argument("invalid Qwen observation selection");
    std::size_t j=0;
    for (std::size_t i=0;i<scores.size();++i) {
        const auto s=scores[i];
        if (!std::isfinite(s)) throw std::invalid_argument("nonfinite Qwen observation score");
        if (j<selected.size() && selected[j]==int(i)) {
            if (result.kept_id<0 || s<=result.kept) { result.kept=s; result.kept_id=int(i); }
            ++j;
        } else if (result.rejected_id<0 || s>result.rejected) {
            result.rejected=s; result.rejected_id=int(i);
        }
    }
    return result;
}
struct Timing {
    double elapsed=0, file_read=0, ple_read=0, matrix=0, recurrence=0, qsa=0,
           worker_dispatch=0,worker_join=0,routed_experts=0,shared_expert=0;
    std::uint64_t tiles=0,rows=0;
};
using Clock=std::chrono::steady_clock;
#ifdef AE_QWEN_OBSERVE
inline thread_local Timing* current_timing=nullptr;
#endif
// With instrumentation compiled out, this is exactly the original call.
template<class F>
decltype(auto) measure(double Timing::* field,F&& fn) {
#ifdef AE_QWEN_OBSERVE
    if (current_timing) {
        struct Record {
            double& value;
            Clock::time_point start=Clock::now();
            ~Record(){value+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
        } record{current_timing->*field};
        return std::forward<F>(fn)();
    }
#else
    (void)field;
#endif
    return std::forward<F>(fn)();
}

// CPU implementation provenance, not part of the fixed-input identity.
// Empty values intentionally represent an older or explicitly unlabeled trace.
struct CpuModes { std::string_view gqa,gdn; };
class Trace {
    struct Row { std::size_t position=0; int token=0; std::uint64_t prefix=0; };
    std::ostream& out_;
    std::string_view backend_,variant_;
    CpuModes modes_;
    std::uint64_t model_bytes_;
    std::size_t shards_;
    std::array<std::size_t,max_positions> wanted_{};
    std::array<Row,max_positions> live_{};
    std::size_t count_=0,live_count_=0,start_=0,rows_=0,prompt_=0;
    // Seven vector boundaries, plus expert selections and sparse-layer QSA.
    static constexpr std::array<std::string_view,9> layer_boundaries{
        "attn_input","attn_mix","attention","ffn_input","ffn_mix","router_logits","layer_output",
        "experts","qsa_groups"};
    std::array<std::bitset<layer_count*layer_boundaries.size()+1>,max_positions> coverage_{};
    bool timing_=false,replay_done_=false;
    int replay_layer_=-1;
    std::array<std::array<Timing,layer_count+2>,2> times_{}; // embedding, 40 layers, head

    const Row* row(std::size_t position) const {
        auto end=live_.begin()+live_count_;
        auto it=std::find_if(live_.begin(),end,[&](const Row& r){return r.position==position;});
        return it==end?nullptr:&*it;
    }
    void mark(const Row& r,int layer,std::string_view boundary) {
        auto index=layer_count*layer_boundaries.size();
        if (layer==int(layer_count)) {
            if (boundary!="logits" || r.position+1!=prompt_)
                throw std::logic_error("unexpected Qwen head observation");
        } else {
            auto at=std::find(layer_boundaries.begin(),layer_boundaries.end(),boundary);
            if (layer<0 || layer>=int(layer_count) || at==layer_boundaries.end() ||
                (boundary=="qsa_groups" && layer%4!=3))
                throw std::logic_error("unexpected Qwen layer observation boundary");
            index=std::size_t(layer)*layer_boundaries.size()+std::size_t(at-layer_boundaries.begin());
        }
        auto pos=std::lower_bound(wanted_.begin(),wanted_.begin()+count_,r.position);
        auto& seen=coverage_[std::size_t(pos-wanted_.begin())];
        if (seen.test(index)) throw std::logic_error("duplicate Qwen observation boundary");
        seen.set(index);
    }
    void header(std::string_view kind,const Row& r,int layer,std::string_view boundary,bool count=true) {
        if (count) mark(r,layer,boundary);
        out_<<"{\"schema\":\""<<schema<<"\",\"backend\":\""<<backend_<<"\",\"kind\":\""<<kind
            <<"\",\"position\":"<<r.position<<",\"token\":"<<r.token<<",\"prefix_hash\":";
        hex_hash(out_,r.prefix);
        out_<<",\"tile_start\":"<<start_<<",\"tile_rows\":"<<rows_<<",\"layer\":"<<layer<<",\"boundary\":\""<<boundary<<"\",\"phase\":\""
            <<(r.position<prompt_?"prefill":"decode")<<'"';
    }
    void checked() { if (!out_) throw std::runtime_error("Qwen observation output failed"); }
public:
    Trace(std::ostream& out,std::string_view backend,std::span<const std::size_t> positions,bool timing,
          std::string_view variant,std::uint64_t model_bytes,std::size_t shards,int replay_layer=-1,CpuModes modes={})
        :out_(out),backend_(backend),variant_(variant),modes_(modes),model_bytes_(model_bytes),shards_(shards),
         count_(positions.size()),timing_(timing),replay_layer_(replay_layer) {
        validate_replay_request(replay_layer,positions,16);
        if ((backend!="cpu" && backend!="cuda-eager") || count_>max_positions || (bool(count_)==timing) ||
            (variant!="q6_k_xl" && variant!="iq3_xxs") || !model_bytes || !shards)
            throw std::invalid_argument("Qwen observation requires either 1..8 positions or timing alone");
        if ((!modes_.gqa.empty() || !modes_.gdn.empty()) &&
            (backend_!="cpu" || (modes_.gqa!="scalar" && modes_.gqa!="shared4" && modes_.gqa!="shared8") ||
             (modes_.gdn!="scalar" && modes_.gdn!="avx2_fma")))
            throw std::invalid_argument("invalid CPU Qwen observation implementation modes");
        std::copy(positions.begin(),positions.end(),wanted_.begin());
        std::sort(wanted_.begin(),wanted_.begin()+count_);
        if (std::adjacent_find(wanted_.begin(),wanted_.begin()+count_)!=wanted_.begin()+count_)
            throw std::invalid_argument("duplicate Qwen observation position");
    }
    void begin_run(std::span<const int> ids) {
        if (count_ && wanted_[count_-1]>=ids.size())
            throw std::invalid_argument("observed positions must be present in the actual input");
        prompt_=ids.size(); live_count_=rows_=0; times_={}; coverage_={}; replay_done_=false;
        out_<<"{\"schema\":\""<<schema<<"\",\"backend\":\""<<backend_
            <<"\",\"kind\":\"metadata\",\"prompt_tokens\":"<<prompt_
            <<",\"prompt_hash\":";
        std::uint64_t hash=hash_seed;
        for (int id:ids) hash=hash_word(hash,std::uint32_t(id));
        hex_hash(out_,hash);
        out_<<",\"timing_comparable\":false,\"weight_identity\":\"unverified_same_local_gguf_required\""
            <<",\"variant\":\""<<variant_<<"\",\"model_bytes\":"<<model_bytes_
            <<",\"shards\":"<<shards_<<",\"positions\":[";
        for (std::size_t i=0;i<count_;++i) out_<<(i?",":"")<<wanted_[i];
        out_<<']';
        if (replay_layer_>=0) out_<<",\"qsa_replay_layer\":"<<replay_layer_;
        if (!modes_.gqa.empty())
            out_<<",\"cpu_gqa_mode\":\""<<modes_.gqa<<"\",\"cpu_gdn_step\":\""<<modes_.gdn<<'"';
        out_<<"}\n"; checked();
    }
    void tile(std::span<const int> history,std::size_t start,std::size_t rows) {
        if (!rows || start>history.size() || rows>history.size()-start)
            throw std::invalid_argument("invalid Qwen observation tile");
        start_=start; rows_=rows; live_count_=0;
        if (!count_) return;
        auto begin=std::lower_bound(wanted_.begin(),wanted_.begin()+count_,start);
        auto end=std::lower_bound(begin,wanted_.begin()+count_,start+rows);
        if (begin==end) return;
        std::uint64_t hash=hash_seed;
        for (std::size_t i=0;i<start+rows && begin!=end;++i) {
            hash=hash_word(hash,std::uint32_t(history[i]));
            if (i==*begin) { live_[live_count_++]={i,history[i],hash}; ++begin; }
        }
    }
    bool wanted(std::size_t position) const { return row(position)!=nullptr; }
    bool matches_tile(std::size_t start,std::size_t rows) const { return start_==start && rows_==rows; }
    bool timing() const { return timing_; }
    // Only borrowed views; the caller owns the live activation or scratch.
    template<class F> void each(F&& fn) const {
        for (std::size_t i=0;i<live_count_;++i) fn(live_[i].position,live_[i].position-start_);
    }
    void vector(std::size_t pos,int layer,std::string_view boundary,std::span<const float> values) {
        auto* r=row(pos); if (!r) return;
        if (values.empty()) throw std::invalid_argument("empty Qwen observation vector");
        std::uint64_t hash=hash_seed;
        double square=0,maximum=0;
        std::size_t finite=0;
        for (float v:values) {
            hash=hash_word(hash,std::bit_cast<std::uint32_t>(v));
            if (!std::isfinite(v)) continue;
            ++finite; square+=double(v)*v; maximum=std::max(maximum,std::abs(double(v)));
        }
        header("vector",*r,layer,boundary);
        out_<<",\"width\":"<<values.size()<<",\"finite\":"<<finite<<",\"bits_hash\":";
        hex_hash(out_,hash); out_<<",\"l2\":"; number(out_,std::sqrt(square));
        out_<<",\"max_abs\":"; number(out_,maximum); out_<<",\"samples\":[";
        auto count=std::min(values.size(),sample_count);
        for (std::size_t i=0;i<count;++i) {
            auto at=count==1?0:i*(values.size()-1)/(count-1);
            out_<<(i?",[":"[")<<at<<','; number(out_,values[at]); out_<<']';
        }
        out_<<"]}\n"; checked();
    }
    void vectors(int layer,std::string_view boundary,std::span<const float> values,std::size_t width) {
        if (!live_count_) return;
        if (!width || values.size()!=rows_*width) throw std::invalid_argument("invalid Qwen observation vectors");
        each([&](auto pos,auto r){vector(pos,layer,boundary,values.subspan(r*width,width));});
    }
    void selection(std::size_t pos,int layer,std::string_view boundary,std::span<const int> ids,
                   std::span<const float> weights={},Cutoff cut={}) {
        auto* r=row(pos); if (!r) return;
        if (!weights.empty() && weights.size()!=ids.size()) throw std::invalid_argument("invalid Qwen observation weights");
        header("selection",*r,layer,boundary);
        out_<<",\"mode\":\""<<(boundary=="qsa_groups"?(ids.empty()?"dense":"sparse"):"ranked")<<"\",\"ids\":[";
        for (std::size_t i=0;i<ids.size();++i) out_<<(i?",":"")<<ids[i];
        out_<<"],\"weights\":[";
        for (std::size_t i=0;i<weights.size();++i) { if(i) out_<<','; number(out_,weights[i]); }
        out_<<"],\"cutoff\":";
        if (cut.kept_id<0 || cut.rejected_id<0) out_<<"null";
        else {
            out_<<"{\"kept_id\":"<<cut.kept_id<<",\"rejected_id\":"<<cut.rejected_id<<",\"kept\":";
            number(out_,cut.kept); out_<<",\"rejected\":"; number(out_,cut.rejected); out_<<'}';
        }
        out_<<"}\n"; checked();
    }
    bool replay_wanted(std::size_t pos,int layer) const {
        return layer==replay_layer_ && wanted(pos);
    }
    // Byte-independent exact FP32 words, one bounded private record. No
    // model weights, raw prompt or future pooled groups are included.
    void qsa_replay(std::size_t pos,int layer,std::span<const float> query,
                    std::span<const float> pools,std::span<const float> scores) {
        const auto* r=row(pos);
        const auto groups=(pos+1)/4;
        if (!r || !replay_wanted(pos,layer) || replay_done_ || groups<=512 ||
            groups>replay_max_groups || query.size()!=512 || pools.size()!=groups*128 ||
            scores.size()!=groups)
            throw std::logic_error("unexpected QSA replay payload");
        const auto words=[&](std::string_view name,std::span<const float> values) {
            constexpr char hex[]="0123456789abcdef";
            out_<<",\""<<name<<"\":\"";
            for (float v:values) {
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite QSA replay payload");
                const auto bits=std::bit_cast<std::uint32_t>(v);
                char word[8];
                for (unsigned i=0;i<8;++i) word[i]=hex[(bits>>(28-4*i))&15];
                out_.write(word,8);
            }
            out_<<'"';
        };
        header("qsa_replay",*r,layer,"qsa_groups",false);
        words("query_f32",query); words("pools_f32",pools); words("scores_f32",scores);
        out_<<"}\n"; checked(); replay_done_=true;
    }
    Timing* timing_layer(int layer) {
        if (!timing_) return nullptr;
        if (layer<-1 || layer>int(layer_count)) throw std::invalid_argument("Qwen observation layer out of range");
        auto& t=times_[start_<prompt_?0:1][std::size_t(layer+1)];
        ++t.tiles; t.rows+=layer==int(layer_count)?1:rows_;
        return &t;
    }
    void require_complete() const {
        if (replay_layer_>=0 && !replay_done_) throw std::runtime_error("missing QSA replay payload");
        for (std::size_t i=0;i<count_;++i) {
            // mark() admits only the expected unique boundaries. A head is
            // required only when the final fixed input row is selected.
            const auto expected=layer_count*8+layer_count/4+(wanted_[i]+1==prompt_?1:0);
            if (coverage_[i].count()!=expected)
                throw std::runtime_error("incomplete Qwen observation coverage");
        }
    }
    void finish(std::string_view reason) {
        if (timing_) for (std::size_t phase=0;phase<times_.size();++phase)
            for (std::size_t l=0;l<times_[phase].size();++l) {
                const auto& t=times_[phase][l]; if (!t.tiles) continue;
                out_<<"{\"schema\":\""<<schema<<"\",\"backend\":\""<<backend_
                    <<"\",\"kind\":\"timing\",\"phase\":\""<<(phase?"decode":"prefill")
                    <<"\",\"layer\":"<<int(l)-1<<",\"tiles\":"<<t.tiles<<",\"rows\":"<<t.rows;
                for (auto [name,value]:std::array<std::pair<std::string_view,double>,10>{{
                    {"elapsed_ms",t.elapsed},{"file_read_ms",t.file_read},{"ple_read_ms",t.ple_read},
                    {"matrix_inclusive_ms",t.matrix},{"recurrence_inclusive_ms",t.recurrence},
                    {"qsa_ms",t.qsa},{"worker_dispatch_ms",t.worker_dispatch},{"worker_join_ms",t.worker_join},
                    {"routed_experts_inclusive_ms",t.routed_experts},{"shared_expert_inclusive_ms",t.shared_expert}}}) {
                    out_<<",\""<<name<<"\":"; number(out_,value);
                }
                out_<<"}\n";
            }
        out_<<"{\"schema\":\""<<schema<<"\",\"backend\":\""<<backend_<<"\",\"kind\":\"finish\",\"reason\":\""<<reason<<"\"}\n";
        out_.flush(); checked();
    }
};
#ifdef AE_QWEN_OBSERVE
inline thread_local Trace* cpu_trace=nullptr;
class LayerScope {
    Timing* prior_;
    double *dispatch_,*join_;
    Clock::time_point began_{};
public:
    explicit LayerScope(int layer):prior_(current_timing),dispatch_(worker_timing::dispatch),join_(worker_timing::join) {
        current_timing=cpu_trace?cpu_trace->timing_layer(layer):nullptr;
        worker_timing::dispatch=current_timing?&current_timing->worker_dispatch:nullptr;
        worker_timing::join=current_timing?&current_timing->worker_join:nullptr;
        if (current_timing) began_=Clock::now();
    }
    ~LayerScope() {
        if (current_timing) current_timing->elapsed+=std::chrono::duration<double,std::milli>(Clock::now()-began_).count();
        current_timing=prior_; worker_timing::dispatch=dispatch_; worker_timing::join=join_;
    }
    LayerScope(const LayerScope&)=delete;
};
// Borrowed trace scoped to one submitter. No helper thread can retain it.
struct CpuTraceScope {
    Trace* prior;
    explicit CpuTraceScope(Trace* trace):prior(std::exchange(cpu_trace,trace)) {}
    ~CpuTraceScope(){cpu_trace=prior;}
    CpuTraceScope(const CpuTraceScope&)=delete;
};
#endif
} // namespace ae::qwen::observe
