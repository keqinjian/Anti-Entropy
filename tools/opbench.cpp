// Real hidden states and routes, measured outside the request timing path.
// Read-only inputs live on the model stream. Candidate outputs are private.
#include <anti_entropy/engine.hpp>
#include "codec/gated.cuh"
#include "codec/batch.cuh"
#include "execution/operator_probe.hpp"
#include "opbench_state.hpp"
#include "opbench_oracle.hpp"
#include "opbench_bunny.hpp"
#include "opbench_slice.hpp"
#ifdef AE_SERVER
#include "server/protocol.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <bit>
#include <cublas_v2.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

namespace {
using namespace ae;
using namespace ae::cuda;
using qwen::Matrix;
using qwen::Workspace;
using qwen::Layer;

using bench::Trial;
using bench::read;

struct Probe : qwen::detail::OperatorProbe {
    const Model* model=nullptr;
    std::set<int> layers;
    std::vector<int> shapes;
    int rounds=9,rows=0,projections=0,routed=0;
    int prefix=0;
    bool retain=false,state=false,both=false;
    MatmulMode mode=MatmulMode::strict;
    int used=0,p50=0,p95=0,peak=0;
    uint64_t routes=0;

    void measure(int layer,const char* op,int k,int m,int n,cudaStream_t s,
                 std::vector<Trial> trials,const bench::Oracle& oracle,int multiplicity=1) {
        const size_t elements=size_t(n)*m;
        Buffer output(elements*4);
        auto* dst=output.data<float>();
        bench::measure_trials(trials,dst,rounds,s);
        std::vector<float> ref;
        uint64_t reference=0;
        for (auto& t:trials) {
            // Poison unwritten tails to keep accidental partial work visible.
            check(cudaMemsetAsync(dst,0xff,elements*4,s));
            t.run(dst);
            auto y=read(dst,elements,s);
            if (ref.empty()) {
                ref=y;
                for (float value:ref) reference=reference*1000003+std::bit_cast<uint32_t>(value);
            }
            double error=0,norm=0,maximum=0;
            for (size_t i=0;i<elements;++i) {
                double diff=double(y[i])-ref[i];
                error+=diff*diff;
                norm+=double(ref[i])*ref[i];
                maximum=std::max(maximum,std::abs(diff));
            }
            if (!std::isfinite(error)) throw std::runtime_error("non-finite operator output");
            auto ordered=t.us;
            std::sort(ordered.begin(),ordered.end());
            const double median=ordered[rounds/2];
            std::cout<<layer<<','<<rows<<','<<op<<','<<t.name<<','<<n<<','<<m<<','<<k
                     <<','<<used<<','<<p50<<','<<p95<<','<<peak<<','<<median
                     <<','<<ordered[(rounds*95-1)/100]<<','<<2.*n*m*k*multiplicity/median/1.e6
                     <<','<<std::sqrt(error/std::max(norm,1.e-60))<<','<<maximum<<','<<oracle.relative(y)<<','<<reference<<','<<routes;
            for (double us:t.us) std::cout<<','<<us;
            std::cout<<'\n';
        }
    }

    void project(int layer,int start,int n,const Layer& l,const Workspace& w,
                 const qwen::Context& ctx,cudaStream_t s) override {
        if (start!=prefix || n!=rows || !layers.contains(layer)) return;
        ++projections;
        if (!shapes.empty()) {
            bench::BunnySweep sweep{layer,n,rounds,s,retain};
            for (int size:shapes) if (size<32) sweep.hc(l.attn,w.residual,size);
            if (std::ranges::max(shapes)>=32) {
                const auto& projection=layer%4==3?l.attention.q:l.recurrent.qkvz;
                sweep.q8(projection,w.x,shapes);
                if (both) {
                    sweep.retain=false;
                    sweep.q8(projection,w.x,shapes);
                }
            }
            return;
        }
        if (state) {
            const bench::StateReplay replay{layer,start,n,rounds,s};
            if (layer%4==3) replay.sparse(l.attention,w,ctx);
            else replay.delta(l.recurrent,w.x,ctx);
            return;
        }
        matrices(layer,n,l,w,s,false);
    }

    void attended(int layer,int start,int n,const Layer& l,const Workspace& w,cudaStream_t s) override {
        if (!state && shapes.empty() && start==prefix && n==rows && layers.contains(layer))
            matrices(layer,n,l,w,s,true);
    }

    void matrices(int layer,int n,const Layer& l,const Workspace& w,cudaStream_t s,bool output) {
        used=p50=p95=peak=0;
        routes=0;
        // The operator harness also exposes the historical split-half
        // dense kernel in the two compensated modes for isolated comparisons.
        auto profile=qwen::prefill_math(mode,layer);
        if (mode==MatmulMode::compensated || mode==MatmulMode::compensated4) profile.dense=mode;
        Dense baseline(s,true),candidate(s,true,-1,profile);
        auto test=[&](const Matrix& a,const char* name,const char* weight,const float* input,int batch) {
            const size_t bytes=size_t(a.rows)*a.cols*4;
            Buffer ref(retain?bytes:0),panel(retain && mode!=MatmulMode::strict?bytes:0);
            auto add=[&](std::vector<Trial>& trials,Dense& d,const char* label,Buffer& cache) {
                d.retain(a.format,a.data,cache.data<float>(),a.cols,a.rows,s);
                trials.push_back({label,[&](float* y){
                    if (!d.multiply(a.format,a.data,input,y,a.cols,a.rows,batch,0,cache.data()))
                        throw std::runtime_error("unsupported retained projection");
                }});
            };
            std::vector<Trial> trials={{"strict-temporary",[&](float* y){ a(input,y,s,batch); }}};
            if (retain) add(trials,baseline,"strict-retained",ref);
            const auto path=candidate.path(a.format,a.cols,a.rows,batch,retain);
            if (path.tensor()) {
                const auto profile_name=path.layout==Layout::q8_digits?"q8x3":
                                        profile.dense==MatmulMode::fast?"fast":"fp16-pair";
                const auto label=std::string(profile_name)+(retain?"-retained":"-temporary");
                if (retain) add(trials,candidate,label.c_str(),panel);
                else trials.push_back({label,[&](float* y){
                    if (!candidate.multiply(a.format,a.data,input,y,a.cols,a.rows,batch))
                        throw std::runtime_error("unsupported temporary projection");
                }});
            }
            measure(layer,name,a.cols,a.rows,batch,s,std::move(trials),
                    {*model,layer,weight,input,a.cols,a.rows,batch,s});
        };
        if (output) {
            test(l.projection,"attn-out",layer%4==3?"attn_output":"ssm_out",w.attn,n);
            return;
        }
        if (layer%4==3) test(l.attention.q,"query","attn_q",w.x,n);
        else test(l.recurrent.qkvz,"qkvz","attn_qkv_gate",w.x,n);
        test(l.shared[0],"shared-gate","ffn_gate_shexp",w.x,n);
        // These buffers still contain the last mixer tile. Tiny tails
        // have their own fused path and never materialize packed scores.
        const int tile=(n-1)%Workspace::mixer_rows+1;
        if (tile>=32) {
            test(l.attn.down,"hc-down","hc_attn_down_inject",w.normal,tile);
            test(l.attn.up,"hc-up","hc_attn_up",w.scores,tile);
        }
    }

    void experts(int layer,int n,const Layer& l,const Workspace& w,cudaStream_t s) override {
        if (state || !layers.contains(layer) || n!=rows) return;
        ++routed;
        if (!shapes.empty()) return;
        auto counts=read(w.offsets,257,s);
        routes=0;
        for (int v:counts) routes=routes*1000003+v;
        for (int index:read(w.order,n*8,s)) routes=routes*1000003+index;
        for (int i=0;i<256;++i) counts[i]=counts[i+1]-counts[i];
        counts.pop_back();
        std::sort(counts.begin(),counts.end());
        used=256-int(std::count(counts.begin(),counts.end(),0));
        p50=counts[127]; p95=counts[243]; peak=counts.back();
        Buffer hidden(size_t(n)*4096*4),up(size_t(n)*4096*4);
        const bool packed=l.experts[0].format==Encoding::Q6x4;
        auto raw=[&](int p,float* y,ExpertPath impl={}) {
            const auto& a=l.experts[p];
            const float* x=p==2 ? hidden.data<float>() : w.x;
            impl.grouped_raw(a.data,x,y,a.cols,a.rows,n*8,w.offsets,w.order,nullptr,p==2?1:8,s);
        };
        auto gate_raw=[&](float* y,ExpertPath impl={}) {
            raw(0,y,impl);
            raw(1,up.data<float>(),impl);
            swiglu(y,up.data<float>(),n*4096,s);
        };
        auto gate=[&](float* y) {
            if (!packed) return gate_raw(y);
            gated_q6x4(l.experts[0].data,l.experts[1].data,w.x,y,up.data<float>(),n,w.top,w.offsets,w.order,s);
        };
        auto down=[&](float* y) {
            if (!packed) return raw(2,y);
            down_q6x4(l.experts[2].data,hidden.data<float>(),y,n,w.top,w.offsets,w.order,s);
        };
        gate(hidden.data<float>());
        const auto math=qwen::prefill_math(mode,layer);
        Dense candidate(s,true,-1,math);
        const auto path=candidate.experts(l.experts[0].format,n,math.routed);
        std::vector<Trial> gates={{"strict",gate}}, downs={{"strict",down}};
        auto packed_trial=[&](const char* label,RoutedMath math) {
            const ExpertPath impl{path.scratch,math};
            gates.push_back({label,[&,impl](float* y){
                impl.gate(l.experts[0].data,l.experts[1].data,w.x,y,up.data<float>(),n,w.top,w.offsets,w.order,s);
            }});
            // Isolate the second operator. Each arm gets the strict hidden state.
            downs.push_back({label,[&,impl](float* y){
                impl.down(l.experts[2].data,hidden.data<float>(),y,n,w.top,w.offsets,w.order,s);
            }});
        };
        if (!packed && (path.math==RoutedMath::i8x2 || path.math==RoutedMath::i8x3)) {
            const char* label=path.math==RoutedMath::i8x2 ? "q6-slot-i8x2" : "q6-slot-i8x3";
            gates.push_back({label,[&](float* y) {
                for (int p:{0,1})
                    path.slot_projection(p,l.experts[p].data,w.x,y,n,w.top,w.offsets,w.order,nullptr,s);
            }});
            downs.push_back({label,[&](float* y) {
                path.slot_projection(2,l.experts[2].data,hidden.data<float>(),y,n,w.top,w.offsets,w.order,nullptr,s);
            }});
        } else if (path.math==RoutedMath::f16) {
            gates.push_back({"q6-f16",[&](float* y){gate_raw(y,path);}});
            downs.push_back({"q6-f16",[&](float* y){raw(2,y,path);}});
        } else if (path.math==RoutedMath::i8) {
            packed_trial("q6x4-i8x1",path.math);
        } else if (path.math==RoutedMath::i8x2) {
            packed_trial("q6x4-i8x2",path.math);
        } else if (path.math==RoutedMath::i8x3 || path.math==RoutedMath::i8x4) {
            packed_trial("q6x4-i8x3",RoutedMath::i8x3);
            if (path.math==RoutedMath::i8x4) packed_trial("q6x4-i8x4",path.math);
        }
        measure(layer,"gate-up",2048,512,n*8,s,std::move(gates),
                {*model,layer,"ffn_gate_exps",w.x,2048,512,n*8,s,w.top,true},2);
        measure(layer,"down",512,2048,n*8,s,std::move(downs),
                {*model,layer,"ffn_down_exps",hidden.data<float>(),512,2048,n*8,s,w.top});
    }
};
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
#else
int main(int argc,char** argv) try {
#endif
    if (argc<6) throw std::invalid_argument(
        "ae_opbench WEIGHTS PROMPT ROWS MODE LAYER... [--rounds N] [--gpu ID] [--cores N] [--retain | --both | --state] [--bunny N] [--slice] [--prefix N] [--chat TOKENS WINDOW] [--draft MTP LOOKUP AUTO] [--turn INPUT OUTPUT LIMIT PROPOSED ACCEPTED BATCHES]");
    Probe probe;
    probe.rows=std::stoi(argv[3]);
    probe.mode=parse_matmul(std::filesystem::path(argv[4]).string());
    struct Turn {
        unsigned input,output,limit,proposed,accepted,batches;
    };
    std::vector<Turn> history;
    Request r;
    bool slice=false;
    unsigned cores=4;
    int device=0,request_tokens=0,window=0;
    for (int i=5;i<argc;++i) {
        const auto arg=std::filesystem::path(argv[i]).string();
        if (arg=="--gpu" && i+1<argc) device=std::stoi(argv[++i]);
        else if (arg=="--slice") slice=true;
        else if (arg=="--cores" && i+1<argc) cores=std::stoul(argv[++i]);
        else if (arg=="--rounds" && i+1<argc) probe.rounds=std::stoi(argv[++i]);
        else if (arg=="--bunny" && i+1<argc) probe.shapes.push_back(std::stoi(argv[++i]));
        else if (arg=="--chat" && i+2<argc) {
            request_tokens=std::stoi(argv[++i]);
            window=std::stoi(argv[++i]);
        }
        else if (arg=="--draft" && i+3<argc) {
            r.mtp=std::stoi(argv[++i]);
            r.lookup=std::stoi(argv[++i]);
            r.adaptive_mtp=std::stoi(argv[++i])!=0;
        }
        else if (arg=="--turn" && i+6<argc) {
            auto take=[&]{ return unsigned(std::stoul(argv[++i])); };
            history.push_back({take(),take(),take(),take(),take(),take()});
        }
        else if (arg=="--retain") probe.retain=true;
        else if (arg=="--both") probe.retain=probe.both=true;
        else if (arg=="--state") probe.state=true;
        else if (arg=="--prefix" && i+1<argc) probe.prefix=std::stoi(argv[++i]);
        else probe.layers.insert(std::stoi(argv[i]));
    }
    if (probe.layers.empty() || *probe.layers.begin()<0 || *probe.layers.rbegin()>=40 ||
        probe.rows<(probe.state?1:32) || probe.rows>4096 || probe.rounds<3 || probe.rounds>101 || !(probe.rounds%2))
        throw std::invalid_argument("select layers 0..39, rows 32..4096 (state 1..4096) and odd rounds 3..101");
    if (probe.prefix<0 || probe.prefix>262143-probe.rows)
        throw std::invalid_argument("--prefix requires room for the replay window and one output token");
    if (probe.both && probe.shapes.empty()) throw std::invalid_argument("--both needs --bunny");
    for (int n:probe.shapes) {
        if (probe.state || n>probe.rows || (n!=2 && n!=3 && n<32))
            throw std::invalid_argument("--bunny needs 2, 3 or 32..ROWS, without --state");
        if (n>=32 && (probe.mode!=MatmulMode::guarded || *probe.layers.rbegin()>=16 ||
                      probe.rows<1024 || probe.rows%64))
            throw std::invalid_argument("Bunny Q8 needs guarded layers 0..15 and aligned ROWS >= 1024");
    }
    if (probe.state && (probe.mode!=MatmulMode::strict || probe.retain))
        throw std::invalid_argument("--state uses strict mode without --retain");
    if (!probe.state && probe.mode==MatmulMode::strict && !probe.retain)
        throw std::invalid_argument("strict comparison requires --retain");
    if (slice && (probe.shapes.empty() || probe.prefix || request_tokens || !history.empty()))
        throw std::invalid_argument("--slice requires --bunny without session replay");
    if (cores<2) throw std::invalid_argument("CUDA calibration needs at least two CPU cores");
    limit_cores(cores);
    std::ifstream f(std::filesystem::path(argv[2]),std::ios::binary);
    if (!f) throw std::runtime_error("cannot read workload");
    auto model=read_model(std::array{std::filesystem::path(argv[1])});
    // Only the full comparison replays the raw Q6_K and Q6x4 kernels.
    // Check all three matrices before allocating a device or timing a trial.
    if (!probe.state && probe.shapes.empty()) {
        for (int layer:probe.layers) for (auto name:{"ffn_gate_exps","ffn_up_exps","ffn_down_exps"}) {
            const auto& t=model.find("blk."+std::to_string(layer)+"."+name+".weight");
            if (t.type!="Q6_K")
                throw std::invalid_argument("expert comparison requires Q6_K, found "+t.type+" in "+t.name);
        }
    }
    probe.model=&model;
    qwen::Tokenizer tokenizer(model.parts.front());
    std::string prompt{std::istreambuf_iterator<char>(f),{}};
    if (request_tokens) {
#ifdef AE_SERVER
        namespace wire=ae::server::detail;
        ae::server::Options options;
        options.context=262144;
        try {
            const auto call=wire::parse(wire::Api::chat,prompt,options);
            const auto& input=call.input;
            r.ids=tokenizer.chat(input.messages,input.effort,input.tools,input.preserve_thinking);
        } catch (const wire::Error& e) {
            throw std::runtime_error(e.message);
        }
        if (r.ids.size()!=size_t(request_tokens)) throw std::runtime_error("service token count changed");
#else
        throw std::runtime_error("replaying chat requests requires -DAE_SERVER=ON");
#endif
    } else r.ids=tokenizer.chat(prompt,false);
    const int length=probe.prefix+probe.rows;
    if (r.ids.size()<size_t(length)) throw std::runtime_error("not enough prompt tokens");
    r.ids.resize(length);
    r.max_tokens=1;
    r.dispatch=qwen::Dispatch::eager;
    r.context=std::max(8192,length+1);
    unsigned cached=0;
    for (const auto& t:history) {
        if (t.input<=cached || t.input>unsigned(probe.prefix) || !t.output || t.output>t.limit ||
            t.limit>262144-t.input)
            throw std::invalid_argument("invalid preceding turn in chat trace");
        cached=t.input+t.output-1;
        r.context=std::max(r.context,t.input+t.limit);
    }
    if (cached>unsigned(probe.prefix)) throw std::invalid_argument("history exceeds cache range");
    r.prefix_cache=probe.prefix!=0;
    r.window=window?window:(probe.prefix?4096:probe.rows);
    r.sgemm=true;
    Limits lim;
    lim.cores=cores;
    lim.ram=24576*MiB;
    lim.gpus={device};
    lim.caps={UINT64_MAX};
    auto host=ae::probe(lim.gpus);
    if (host.devices.empty()) throw std::runtime_error("selected GPU unavailable");
    const auto& gpu=host.devices.front();
    if (slice) {
        if (auto mode=boost_matmul(model,host,lim,r))
            std::cerr<<"bunny_boost="<<matmul_name(*mode)<<'\n';
        if (gpu.sm<80) {
            // Volta's paired FP16 and Turing's staged prefill both omit
            // Q8x4 digits. Their short HC verification still uses FP32.
            std::erase_if(probe.shapes,[](int n){ return n>=32; });
            if (probe.shapes.empty()) throw std::runtime_error("select --bunny 2 or 3 for this GPU");
            r.ids.resize(32);
            probe.rows=32;
        }
    }
    int driver=0,runtime=0;
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    int major=0,minor=0,patch=0;
    cublasGetProperty(MAJOR_VERSION,&major);
    cublasGetProperty(MINOR_VERSION,&minor);
    cublasGetProperty(PATCH_LEVEL,&patch);
    uint64_t key=0;
    for (int id:r.ids) key=key*1000003+id;
    std::cerr<<gpu.name<<" sm_"<<gpu.sm<<" PCI "<<gpu.pci<<" driver_api="<<driver
             <<" runtime="<<runtime<<" cublas="<<major<<'.'<<minor<<'.'<<patch<<" input_key="<<key<<'\n';
    if (!probe.shapes.empty()) {
        std::cerr<<"bunny_binding="<<ae::cuda::bunny::binding(device)<<'\n';
        std::cout<<"layer,rows,op,candidate,n,m,k,retained,graph,scratch,exact,median_us,p95_us";
    } else if (probe.state)
        std::cout<<"layer,rows,op,path,prefix,reference,committed,median_us,p95_us,restore_median_us";
    else
        std::cout<<"layer,rows,op,path,n,m,k,active,bucket_p50,bucket_p95,bucket_max,median_us,p95_us,tflops,rel_l2,max_abs,fp64_sample_rel_l2,reference,routes";
    for (int i=0;i<probe.rounds;++i) std::cout<<",us_"<<i+1;
    if (probe.state) for (int i=0;i<probe.rounds;++i) std::cout<<",restore_us_"<<i+1;
    std::cout<<'\n'<<std::setprecision(9);
    if (slice) {
        const auto budget=(probe.rows<1024 ? 512 : probe.rows<=2048 ? 768 : 1024)*MiB;
        require_budget("VRAM",budget,gpu.free);
        require_budget("RAM",budget,host.free_ram);
        check(cudaSetDevice(device));
        bench::calibrate_slices(model,r.ids,probe.layers,probe.shapes,probe.rounds,probe.retain,probe.both);
        return 0;
    }
    Callbacks cb;
    cb.on_plan=[](const auto& p) {
        if (p.resident!=40) throw std::runtime_error("operator capture requires resident weights");
    };
    Engine engine(model,host,lim,r,cb);
    // Recreate each committed suffix by decoding. The terminal stop token
    // is sampled but is not committed to the continuation cache.
    cached=0;
    for (const auto& t:history) {
        auto previous=r;
        previous.ids.resize(t.input);
        previous.max_tokens=t.limit;
        const auto out=engine.run(previous);
        if (out.cached_tokens!=cached || out.generated.size()!=t.output ||
            !std::equal(out.generated.begin(),out.generated.end()-1,r.ids.begin()+t.input))
            throw std::runtime_error("preceding answer or cache boundary changed");
        if (out.proposed!=t.proposed || out.accepted!=t.accepted || out.verified_batches!=t.batches)
            throw std::runtime_error("preceding speculative trace changed");
        cached=t.input+t.output-1;
    }
    if (cached<unsigned(probe.prefix)) {
        auto warm=r;
        warm.ids.resize(probe.prefix);
        if (engine.run(warm).cached_tokens!=cached)
            throw std::runtime_error("prefix did not extend the reconstructed history");
    }
    Probe::active=&probe;
    const auto completion=engine.run(r);
    Probe::active=nullptr;
    if (completion.cached_tokens!=unsigned(probe.prefix))
        throw std::runtime_error("state replay missed the requested prefix");
    if (probe.projections!=int(probe.layers.size()) || (!probe.state && probe.routed!=probe.projections))
        throw std::runtime_error("missing real operator inputs, use a resident Q6 plan");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
