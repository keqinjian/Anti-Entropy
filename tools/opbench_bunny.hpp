#pragma once
#include "codec/bunny_ops.hpp"
#include "execution/qwen_workspace.hpp"
#include "opbench_trial.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <span>

namespace ae::bench {

// The probe borrows one live layer. All trial outputs, panels and graphs
// are private, and none outlive the callback.
struct BunnySweep {
    int layer,rows,rounds;
    cudaStream_t stream;
    bool retain;

    void measure(const char* op,int n,int m,int k,int calls,std::vector<Trial>& trials,
                 float* dst,size_t count,std::span<const float> reference={}) const {
        const bool graph=calls>1 || std::string_view(op)=="verify";
        const size_t guard=graph ? 32 : 64*m;
        measure_trials(trials,dst,rounds,stream);
        std::vector<float> first;
        for (auto& t:trials) {
            check(cudaMemsetAsync(dst,0xff,(count+guard)*sizeof(float),stream));
            t.run(dst);
            auto output=read(dst,count+guard,stream);
            if (!std::all_of(output.begin()+count,output.end(),[](float x) {
                    return std::bit_cast<unsigned>(x)==0xffffffffu;
                })) throw std::runtime_error("operator wrote beyond logical rows");
            if (reference.empty()) {
                first.assign(output.begin(),output.begin()+count);
                reference=first;
            }
            const bool exact=std::memcmp(reference.data(),output.data(),count*sizeof(float))==0;
            if (!std::all_of(output.begin(),output.begin()+count,[](float x){ return std::isfinite(x); }))
                throw std::runtime_error("non-finite operator output");
            auto ordered=t.us;
            std::sort(ordered.begin(),ordered.end());
            const bool panel=t.name=="panel";
            std::cout<<layer<<','<<rows<<','<<(panel?"hc-panel":op)<<','<<(panel?"0":t.name)<<','<<n<<','<<m<<','<<k
                     <<','<<(panel || (!graph && retain))<<','<<graph<<','<<(graph?0:cuda::Dense::max_elements*sizeof(float))
                     <<','<<exact<<','<<ordered[rounds/2]/calls<<','<<ordered[(rounds*95-1)/100]/calls;
            for (double us:t.us) std::cout<<','<<us/calls;
            std::cout<<'\n';
        }
    }

    void hc(const qwen::Mixer& mixer,const float* residual,int n,bool compare_panel=false) const {
        using namespace cuda;
        if (mixer.down.format!=Encoding::Q8_0 || mixer.up.format!=Encoding::Q8_0 ||
            mixer.down.rows!=260 || mixer.down.cols!=8192 || mixer.up.cols!=256 || mixer.up.rows!=8192)
            throw std::runtime_error("expected Qwen4 packed HC");
        // Cycle more than 96 MiB of weights so repeated graph launches do
        // not benchmark a single permanently hot 4 MiB layer.
        constexpr int calls=24;
        const size_t down=260*row_bytes(Encoding::Q8_0,8192),up=8192*row_bytes(Encoding::Q8_0,256);
        const size_t count=calls*n*(260+2048);
        Buffer weights(calls*(down+up)),normal(n*8192*sizeof(float)),out((count+32)*sizeof(float));
        Buffer panels(compare_panel ? calls*hc_verify_bytes : 0),gate(compare_panel ? n*256*sizeof(float) : 0);
        for (int i=0;i<calls;++i) {
            auto* w=weights.data()+i*(down+up);
            check(cudaMemcpyAsync(w,mixer.down.data,down,cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(w+down,mixer.up.data,up,cudaMemcpyDeviceToDevice,stream));
            if (compare_panel) pack_hc_verify(w,w+down,panels.data()+i*hc_verify_bytes,stream);
        }
        std::vector<Trial> trials;
        Graph graph[hc_candidate::local+1];
        auto* result=out.data<float>();
        for (int id:{hc_candidate::shared,hc_candidate::unrolled,hc_candidate::transpose,hc_candidate::local}) {
            if (id==hc_candidate::local && !hc_local()) continue;
            graph[id].record(stream,[&] {
                for (int i=0;i<calls;++i) {
                    auto* w=weights.data()+i*(down+up);
                    auto* low=result+i*n*(260+2048);
                    norm4_packed(residual,mixer.norm,normal.data<float>(),stream,n);
                    mix_q8_packed(w,w+down,normal.data<float>(),low,low+n*260,260,stream,n,id);
                }
            });
            trials.push_back({std::to_string(id),[&,id](float*){ graph[id].launch(stream); }});
        }
        Graph paired;
        if (compare_panel) {
            // Mirror qwen::mixer, including the fused panel prefetch. Packing
            // is a one-time load cost, outside both graph and event timing.
            paired.record(stream,[&] {
                for (int i=0;i<calls;++i) {
                    auto* w=weights.data()+i*(down+up);
                    auto* panel=panels.data()+i*hc_verify_bytes;
                    auto* low=result+i*n*(260+2048);
                    norm4_packed(residual,mixer.norm,normal.data<float>(),stream,n,panel,hc_verify_down_bytes);
                    mix_q8_packed(w,w+down,normal.data<float>(),low,low+n*260,260,stream,n,
                                  hc_candidate::automatic,panel,gate.data<float>());
                }
            });
            trials.push_back({"panel",[&](float*){ paired.launch(stream); }});
        }
        measure("hc",n,260,8192,calls,trials,result,count);
    }

    void q8(const qwen::Matrix& a,const float* input,std::span<const int> shapes,
            bool optional=false) const {
        using namespace cuda;
        const auto profile=[&](Q8Kernel kernel) {
            auto p=qwen::prefill_math(MatmulMode::guarded,layer);
            p.q8=kernel;
            return p;
        };
        Dense base(stream,true,-1,profile(Q8Kernel::baseline));
        if (base.path(a.format,a.cols,a.rows,rows,retain).layout!=Layout::q8_digits) {
            if (optional) return; // e.g. Volta still benefits from HC selection.
            throw std::runtime_error("Q8x4 guarded calibration needs a supported projection");
        }
        Dense mask(base,profile(Q8Kernel::mask)),pad(base,profile(Q8Kernel::pad)),
              split(base,profile(Q8Kernel::split)),wide(base,profile(Q8Kernel::wide));
        Buffer panel(retain ? size_t(a.cols)*a.rows*9/8 : 0),out(size_t(rows+64)*a.rows*sizeof(float));
        if (retain) base.retain(a.format,a.data,panel.data(),a.cols,a.rows,stream);
        auto run=[&](Dense& d,int n,float* y) {
            if (!d.multiply(a.format,a.data,input,y,a.cols,a.rows,n,0,panel.data()))
                throw std::runtime_error("unsupported calibration matrix");
        };
        auto* result=out.data<float>();
        run(base,rows,result);
        const auto full=read(result,size_t(rows)*a.rows,stream);
        for (int n:shapes) if (n>=32) {
            std::vector<Trial> trials;
            auto add=[&](int id,Dense& d) {
                trials.push_back({std::to_string(id),[&](float* y){ run(d,n,y); }});
            };
            // The historical FP32 fallback is timed but never eligible.
            if (n%64 || n<1024) add(0,base);
            if (n%64) {
                add(2,mask);
                add(3,pad);
                add(4,split);
            } else add(1,n<1024?mask:base);
            add(5,wide);
            measure("q8",n,a.rows,a.cols,1,trials,result,size_t(n)*a.rows,full);
        }
    }
};
} // namespace ae::bench
