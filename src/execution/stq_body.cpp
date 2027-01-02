#include "execution/stq_body.hpp"
#include "execution/dflash_cuda.hpp"
#include "execution/qwen_taps.hpp"
#include "execution/stq_attention.hpp"
#include "execution/stq_experts.hpp"
#include "execution/stq_fusion.cuh"
#include "execution/stq_input.hpp"
#include "execution/stq_weights.hpp"
#include "execution/stq_weights.cuh"
#include "backends/memory.hpp"
#include "backends/qwen_ops.cuh"
#include "backends/workspace.hpp"
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::stq {
namespace {
using qwen::TapLayout;
constexpr int layers=40, width=TapLayout::width, vocab=248320, max_outputs=16;
constexpr int graph_rows=Input::trial_rows;
static_assert(TapLayout::split<layers-1);
enum Fusion { attention_rms=1, packed_prefill=2, short_mixer=4 };

// The fixed-size Qwen kernels consume these projections without reshaping.
// Check the pack geometry once at binding, outside the generation loop.
std::string projection_name(const Weights& w,std::string name,int in,int out) {
    if (w.cols(name)!=in || w.rows(name)!=out)
        throw std::runtime_error("unexpected Qwen4 STQ shape: "+name);
    return name;
}

struct Mixer {
    const float* norm;
    std::string down,inject,up;

    Mixer(const Weights& w,const std::string& prefix,bool head=false)
        : norm(w.get(projection_name(w,prefix+"norm.weight",8192,1))),
          down(projection_name(w,prefix+"down.weight",8192,256)),
          inject(head ? "" : projection_name(w,prefix+"inject.weight",8192,4)),
          up(projection_name(w,prefix+"up.weight",256,8192)) {}
};

struct Layer {
    Mixer attn,ffn;
    std::string router,score,gate,up,down;

    Layer(const Weights& w,const std::string& prefix)
        : attn(w,prefix+"hc_attn_"),ffn(w,prefix+"hc_ffn_"),
          router(projection_name(w,prefix+"ffn_gate_inp.weight",width,256)),
          score(projection_name(w,prefix+"ffn_gate_inp_shexp.weight",width,1)),
          gate(projection_name(w,prefix+"ffn_gate_shexp.weight",width,512)),
          up(projection_name(w,prefix+"ffn_up_shexp.weight",width,512)),
          down(projection_name(w,prefix+"ffn_down_shexp.weight",512,width)) {}
};

struct Scratch {
    float *residual,*x,*low,*normal,*gate,*scores,*y,*hidden,*up,*score,*routed,*logits;
    cuda::Routes* top;
    size_t bytes=0;

    explicit Scratch(size_t n,std::byte* base=nullptr) {
        WorkspaceCursor take{base,bytes};
        take(residual,n*4*width);
        take(x,n*width);
        take(low,n*260);
        take(scores,n*256);
        // Attention output and shared FFN output have disjoint lifetimes.
        take(y,n*width);
        auto phase=take.phases();
        phase([&](auto alloc) {
            alloc(normal,n*4*width);
            alloc(gate,n*4*width);
        });
        phase([&](auto alloc) {
            alloc(top,n);
            alloc(score,n);
            alloc(hidden,n*512);
            alloc(up,n*512);
            alloc(routed,n*8*width);
        });
        phase([&](auto alloc) { alloc(logits,std::min<size_t>(n,max_outputs)*vocab); });
    }
};
} // namespace

struct Body::Impl {
    int context,limit;
    Weights weights;
    Input input;
    Attention attention;
    Experts experts;
    const int fuse=[] {
        const char* value=std::getenv("AE_STQ_FUSION");
        return value ? std::atoi(value) : (attention_rms|packed_prefill|short_mixer);
    }();
    cuda::Buffer storage;
    Scratch w;
    Mixer head;
    std::vector<Layer> blocks;
    const bool capture=!std::getenv("AE_STQ_NO_GRAPH");
    const bool prefill=capture && limit>=128 && [] {
        const char* value=std::getenv("AE_STQ_PREFILL_GRAPH");
        return value && *value=='1';
    }();
    const bool append=!std::getenv("AE_STQ_NO_APPEND_LAST");
    cuda::Buffer trial_taps{capture ? sizeof(float)*(prefill ? limit : graph_rows)*TapLayout::stride : 0};
    std::array<cuda::Graph,2*graph_rows> graphs;
    // A graph owns no workspace. Instantiate only the widths actually used.
    std::array<std::array<cuda::Graph,graph_rows-1>,2> trials;
    struct Split { cuda::Graph prefix,tail; };
    std::array<std::array<Split,graph_rows-1>,2> split;
    cuda::Graph window;
    int pending=-1,pending_rows=0;

    Impl(const Container& file,int ctx,int rows)
        : context(ctx),limit(rows),weights(file,rows),input(file,weights,rows),
          attention(weights,ctx,rows),experts(file,rows),storage(Scratch(rows).bytes),
          w(rows,storage.data()),head(weights,"output_hc_",true) {
        projection_name(weights,"output.weight",width,vocab);
        blocks.reserve(layers);
        for (int i=0;i<layers;++i) blocks.emplace_back(weights,"blk."+std::to_string(i)+".");
    }

    bool pack(int n) const {
        // A final short tile would use FP32 activations in the original path.
        return (fuse&packed_prefill) && n>8 && (n%4096==0 || n%4096>8);
    }

    void mix(const Mixer& m,int n,cudaStream_t s,int first=0) {
        cuda::norm4(w.residual+first*4*width,m.norm,w.normal,s,n);
        project(m,n,s);
    }

    void project(const Mixer& m,int n,cudaStream_t s,void* shared=nullptr) {
        // Write the separate STQ projections directly into the layout
        // consumed by the shared Qwen4 activation and residual kernels.
        const int pitch=m.inject.empty() ? 256 : 260;
        if (pitch==260) weights.pair(m.down,m.inject,w.normal,w.low,w.low+256,n,s,pitch);
        else weights.mul(m.down,w.normal,w.low,n,s);
        if (pack(n)) {
            fusion::activate(w.low,w.scores,pitch,n,s);
            weights.mul_half(m.up,w.scores,w.gate,n,s);
        } else {
            cuda::activate_hc(w.low,s,n,w.scores,pitch);
            if ((fuse&short_mixer) && n>=2 && n<=graph_rows) {
                const auto& up=weights.matrix(m.up);
                if (up.format==projection::Format::E4M3)
                    return fusion::project_mix(up.data,up.scales,w.scores,w.normal,w.x,n,s);
            }
            weights.mul(m.up,w.scores,w.gate,n,s);
        }
        if (shared) fusion::mix(w.normal,w.gate,w.x,shared,n,s);
        else cuda::mix(w.normal,w.gate,w.x,s,n);
    }

    void feed_forward(const Layer& b,int i,int n,cudaStream_t s) {
        // Attention's update is consumed before the mixer reuses y for the
        // packed gate/up input. Routing then releases scores for SwiGLU.
        if (fuse&attention_rms) {
            cuda::inject_norm4(w.residual,w.y,w.low,b.ffn.norm,w.normal,s,n);
        } else {
            cuda::inject(w.residual,w.y,w.low,s,n);
            cuda::norm4(w.residual,b.ffn.norm,w.normal,s,n);
        }
        project(b.ffn,n,s,pack(n) ? w.y : nullptr);
        weights.pair(b.router,b.score,w.x,w.scores,w.score,n,s);
        cuda::route(w.scores,w.top,s,n);
        if (pack(n)) {
            weights.mul_half(b.gate,w.y,w.hidden,n,s);
            weights.mul_half(b.up,w.y,w.up,n,s);
            fusion::swiglu(w.hidden,w.up,w.scores,n,s);
            weights.mul_half(b.down,w.scores,w.y,n,s);
        } else {
            weights.pair(b.gate,b.up,w.x,w.hidden,w.up,n,s);
            cuda::swiglu(w.hidden,w.up,n*512,s);
            weights.mul(b.down,w.hidden,w.y,n,s);
        }
        experts.forward(i,w.x,w.top,w.routed,n,s);
        cuda::merge(w.residual,w.low,w.y,w.score,w.routed,w.top,s,n);
    }

    void layer(int i,int n,int pos,cudaStream_t s,float* taps,const int* device_pos,bool trial) {
        const auto& b=blocks[i];
        mix(b.attn,n,s);
        if (taps) qwen::detail::DraftTaps::capture_into(taps,i,w.x,n,s);
        attention.forward(i,pos,n,w.x,w.y,s,device_pos,trial);
        feed_forward(b,i,n,s);
    }

    template<class F>
    void replay(cuda::Graph& graph,int n,cudaStream_t s,float* taps,F record) {
        auto* fixed=trial_taps.data<float>();
        if (!graph) graph.record(s,[&] { record(fixed); });
        graph.launch(s);
        if (taps) cuda::check(cudaMemcpyAsync(taps,fixed,n*TapLayout::stride*sizeof(float),
                                              cudaMemcpyDeviceToDevice,s));
    }

    void execute(int n,int pos,int outputs,cudaStream_t s,float* taps,const int* device_pos,bool trial,
                 int end=layers-1) {
        layer(0,n,pos,s,nullptr,device_pos,trial);
        input.ple(w.residual,pos,n,s,device_pos,trial);
        // Keep PLE's parallel convolution and the optional final head outside
        // the prefill graph. Interior layers share one graph across positions.
        auto middle=[&](float* dst,const int* cursor) {
            for (int i=1;i<end;++i) layer(i,n,pos,s,dst,cursor,trial);
        };
        if (!trial && prefill && s && n==limit)
            replay(window,n,s,taps,[&](float* fixed) { middle(fixed,input.position()); });
        else
            middle(taps,device_pos);
        if (end<layers-1) return;
        finish(n,pos,outputs,s,device_pos,trial);
    }

    void finish(int n,int pos,int outputs,cudaStream_t s,const int* device_pos,bool trial) {
        // A prefix needs the last layer's KV and pooled index, but no
        // subsequent layer consumes its attention result or expert output.
        if (append && !outputs && !device_pos) {
            mix(blocks.back().attn,n,s);
            attention.append_last(pos,n,w.x,s);
            return;
        }
        layer(layers-1,n,pos,s,nullptr,device_pos,trial);
        if (!outputs) return;
        mix(head,outputs,s,n-outputs);
        weights.mul("output.weight",w.x,w.logits,outputs,s);
    }

    const float* forward(std::span<const int> ids,int pos,int outputs,cudaStream_t s,float* taps,bool trial,
                         draft::DFlashCuda* pipeline) {
        if (pending>=0) throw std::logic_error("uncommitted STQ trial");
        if (trial && (ids.size()<2 || ids.size()>graph_rows || outputs!=int(ids.size())))
            throw std::invalid_argument("STQ trial needs 2 to 8 inputs and matching logits");
        if (ids.empty() || ids.size()>size_t(limit) || pos<0 || pos>context-int(ids.size()) ||
            outputs<0 || outputs>std::min(int(ids.size()),max_outputs))
            throw std::invalid_argument("invalid STQ sequence window or logits count");
        const int n=int(ids.size());
        input.embed(ids,pos,w.residual,s);
        if (trial && capture && s && pipeline && taps && pipeline->pipeline()) {
            // Start projecting the taps as soon as the last one is ready.
            auto& pair=split[attention.dense_trial(pos,n)][n-2];
            const auto cursor=input.position();
            replay(pair.prefix,n,s,taps,[&](float* fixed) { execute(n,pos,n,s,fixed,cursor,true,TapLayout::split); });
            pipeline->prefetch(taps,n,pos,s);
            replay(pair.tail,n,s,nullptr,[&](float*) {
                for (int i=TapLayout::split;i<layers-1;++i) layer(i,n,pos,s,nullptr,cursor,true);
                finish(n,pos,n,s,cursor,true);
            });
        } else if (capture && s && n<=graph_rows && (outputs==0 || outputs==n)) {
            // Verify/decode needs every logit, rollback replay needs none.
            // The graph owns no caller addresses, including the tap destination.
            auto& graph=trial ? trials[attention.dense_trial(pos,n)][n-2]
                              : graphs[(outputs ? graph_rows : 0)+n-1];
            replay(graph,n,s,taps,[&](float* fixed) { execute(n,pos,outputs,s,fixed,input.position(),trial); });
        } else {
            execute(n,pos,outputs,s,taps,nullptr,trial);
        }
        if (trial) {
            pending=pos;
            pending_rows=n;
        }
        return outputs ? w.logits : nullptr;
    }
};

Body::Body(const Container& file,int context,int max_rows) {
    if (context<1 || max_rows<1) throw std::invalid_argument("invalid STQ body size");
    impl_=std::make_unique<Impl>(file,context,max_rows);
}
Body::~Body()=default;

void Body::reset(cudaStream_t s) {
    impl_->pending=-1;
    impl_->input.clear(s);
    impl_->attention.clear(s);
}
void Body::checkpoint(cudaStream_t s) {
    if (impl_->pending>=0) throw std::logic_error("uncommitted STQ trial");
    impl_->input.checkpoint(s);
    impl_->attention.checkpoint(s);
}
void Body::restore(cudaStream_t s) {
    impl_->attention.restore(s);
    impl_->input.restore(s);
    impl_->pending=-1;
}
void Body::settle(int pos,std::span<const int> kept,cudaStream_t s) {
    if (pos<0 || impl_->pending!=pos || kept.empty() || kept.size()>size_t(impl_->pending_rows))
        throw std::invalid_argument("invalid STQ trial prefix");
    impl_->input.settle(pos,kept,s,impl_->pending_rows);
    impl_->attention.settle(pos,int(kept.size()),s,impl_->pending_rows);
    impl_->pending=-1;
}
const float* Body::forward(std::span<const int> ids,int pos,int outputs,cudaStream_t s,float* taps,bool trial,
                           draft::DFlashCuda* pipeline) {
    return impl_->forward(ids,pos,outputs,s,taps,trial,pipeline);
}
} // namespace ae::stq
