#pragma once
#include "codec/gated.cuh"
#include "opbench_bunny.hpp"

namespace ae::bench {

// Compare the native and expanded layouts on the same graph and input.
// Replicate a slice on device so each graph reads more than 96 MiB of
// distinct addresses without loading a whole bank from disk.
inline void iq_slices(const Model& model,const BunnySweep& sweep,const float* input,
                      std::span<const int> shapes,int sm,bool iq_mma) {
    using namespace cuda;
    const auto s=sweep.stream;
    auto load=[&](const Tensor& t,std::byte* dst,size_t bytes,size_t total) {
        if (bytes>t.bytes) throw std::runtime_error("short IQ slice: "+t.name);
        std::vector<std::byte> host(bytes);
        BinaryFile(model.owner(t.name).path).read(t.offset,host.data(),bytes);
        check(cudaMemcpyAsync(dst,host.data(),bytes,cudaMemcpyHostToDevice,s));
        check(cudaStreamSynchronize(s));
        for (size_t i=bytes;i<total;i*=2)
            check(cudaMemcpyAsync(dst+i,dst,std::min(i,total-i),cudaMemcpyDeviceToDevice,s));
    };
    if (iq_mma && routed_tensor_supported()) {
        // Keep all 256 buckets. Route the public mixer sample with the
        // selected layer's router, outside both gate/up timings.
        constexpr int n=2048,k=2048,m=512;
        constexpr auto schedule=qwen::prefill_schedule(MatmulMode::guarded);
        for (int layer=schedule.two_digit_start;layer<qwen::blocks;++layer) {
            const auto prefix="blk."+std::to_string(layer)+".ffn_";
            const auto& gate=model.find(prefix+"gate_exps.weight");
            const auto& up=model.find(prefix+"up_exps.weight");
            const auto& router=model.find(prefix+"gate_inp.weight");
            if (gate.type!="IQ3_S" || up.type!=gate.type || router.type!="F32") continue;
            const size_t stride=m*row_bytes(Encoding::IQ3_P,k)*256,plane=iq_mma_expert_bytes*256;
            Buffer bank(2*stride),panels(2*plane),scores(n*256*sizeof(float)),top(n*sizeof(Routes));
            Buffer offsets(257*sizeof(int)),order(n*8*sizeof(int)),out((n*8+64)*m*sizeof(float));
            // Eight 256-value activation blocks per row, two digits and a
            // scale per block. Reuse this slab for the router during setup.
            Buffer scratch(n*8*(2*256+sizeof(float)));
            load(router,scratch.data(),k*256*sizeof(float),k*256*sizeof(float));
            matmul(Encoding::F32,scratch.data(),input,scores.data<float>(),k,256,n,s);
            route(scores.data<float>(),top.data<Routes>(),s,n);
            group_routes(top.data<Routes>(),n,offsets.data<int>(),order.data<int>(),scores.data(),s);
            for (int p:{0,1}) {
                // The retired staging bytes become the MMA operand.
                auto* stage=panels.data()+p*plane;
                auto* dst=bank.data()+p*stride;
                const auto bytes=m*row_bytes(Encoding::IQ3_S,k);
                load(p ? up : gate,stage,20*bytes,256*bytes);
                pack_iq3s_tiles(stage,dst,256*4096,s);
                pack_iq_mma(Encoding::IQ3_P,dst,stage,s);
            }
            const ExpertPath path{scratch.data(),schedule.at(layer).routed};
            std::vector<Trial> trials;
            for (int id:{0,1}) trials.push_back({std::to_string(id),[&,id](float* y) {
                path.iq_gate_up(Encoding::IQ3_P,bank.data(),bank.data()+stride,input,y,n,
                    offsets.data<int>(),order.data<int>(),s,id ? panels.data() : nullptr,
                    id ? panels.data()+plane : nullptr);
            }});
            auto probe=sweep;
            probe.layer=layer;
            probe.retain=false;
            probe.measure("iq-prefill-gate",n,m,k,1,trials,out.data<float>(),size_t(n)*8*m);
            break;
        }
    }
    if (sweep.rows>=1024) {
        // The same projection has different storage costs on either side of
        // the guarded precision boundary. Time one real tensor per layout.
        constexpr auto schedule=qwen::prefill_schedule(MatmulMode::guarded);
        constexpr int n=1024;
        for (bool half:{false,true}) {
            const int begin=half ? schedule.half_start : 0;
            const int end=half ? qwen::blocks : schedule.half_start;
            const auto profile=schedule.at(begin);
            const auto policy=MatrixPolicy::resolve(profile,sm);
            Dense dense(s,true,-1,profile);
            for (bool output:{false,true}) {
                const int k=output ? 4096 : 2048,m=output ? 2048 : 12288;
                const auto enc=output ? Encoding::Q6_K : Encoding::Q5_K;
                if (sweep.rows*2048<n*k || !dense.path(enc,k,m,n,true).retained) continue;
                const char* op=output ? (half ? "iq-half6" : "iq-win6") : (half ? "iq-half5" : "iq-win5");
                for (int layer=begin;layer<end;++layer) {
                    if ((layer%4==3)!=output) continue;
                    const auto& t=model.find("blk."+std::to_string(layer)+
                                            (output ? ".attn_output.weight" : ".attn_qkv_gate.weight"));
                    if (encoding(t.type)!=enc || t.dims!=std::vector<uint64_t>{uint64_t(k),uint64_t(m)}) continue;
                    const auto bytes=m*row_bytes(enc,k);
                    Buffer raw(bytes),panel(policy.retained_bytes(enc,k,m)),out((n+64)*m*sizeof(float));
                    load(t,raw.data(),bytes,bytes);
                    dense.retain(enc,raw.data(),panel.data(),k,m,s);
                    std::vector<Trial> trials;
                    for (int id:{0,1}) trials.push_back({std::to_string(id),[&,id](float* y) {
                        if (!dense.multiply(enc,raw.data(),input,y,k,m,n,0,id ? panel.data() : nullptr))
                            throw std::runtime_error("unsupported IQ projection");
                    }});
                    auto probe=sweep;
                    probe.layer=layer;
                    probe.retain=false;
                    probe.measure(op,n,m,k,1,trials,out.data<float>(),size_t(n)*m);
                    break;
                }
            }
        }
    }
    auto compare=[&](int layer,const char* op,int m,int k,int n,int calls,int batch,auto run) {
        const size_t count=size_t(calls)*batch*m;
        Buffer out((count+32)*sizeof(float));
        Graph graph[2];
        std::vector<Trial> trials;
        for (int id:{0,1}) {
            graph[id].record(s,[&] {
                for (int i=0;i<calls;++i) run(id,i,out.data<float>()+i*batch*m);
            });
            trials.push_back({std::to_string(id),[&,id](float*){ graph[id].launch(s); }});
        }
        auto probe=sweep;
        probe.layer=layer;
        probe.measure(op,n,m,k,calls,trials,out.data<float>(),count);
    };
    if (sm==70 || sm>=80) {
        const auto& t=model.find("blk."+std::to_string(sweep.layer)+".attn_qkv_gate.weight");
        constexpr int m=12288,k=2048,calls=6;
        const size_t raw=m*row_bytes(Encoding::Q5_K,k),packed=m*(sm==70 ? q5_dot_row : 8*q5_panel_bytes);
        if (t.type!="Q5_K" || t.dims!=std::vector<uint64_t>{k,m})
            throw std::runtime_error("expected Q5_K input projection");
        Buffer w(calls*raw),panel(calls*packed),scratch(3*k*sizeof(float));
        load(t,w.data(),raw,calls*raw);
        (sm==70 ? cache_q5_dot : cache_q5)(w.data(),panel.data(),calls*m,s);
        for (int n:shapes) if (n==2 || n==3)
            compare(sweep.layer,"iq-q5",m,k,n,calls,n,[&](int id,int i,float* y) {
                if (sm==70) volta_q5_qkvz(id ? panel.data()+i*packed : w.data()+i*raw,input,y,n,scratch.data<float>(),s,id!=0);
                else if (id) verify_q5(panel.data()+i*packed,input,y,m,n,s);
                else matmul(Encoding::Q5_K,w.data()+i*raw,input,y,k,m,n,s);
            });
    }

    for (int layer=3;layer<qwen::blocks;layer+=4) {
        const auto& t=model.find("blk."+std::to_string(layer)+".attn_output.weight");
        constexpr int m=2048,k=4096,calls=16;
        if (t.type!="Q6_K" || t.dims!=std::vector<uint64_t>{k,m}) continue;
        Buffer w(calls*t.bytes);
        load(t,w.data(),m*row_bytes(Encoding::Q6_K,k),calls*t.bytes);
        for (int n:shapes) if (n==2 || n==3)
            compare(layer,"iq-q6",m,k,n,calls,n,[&](int id,int i,float* y) {
                auto* src=w.data()+i*t.bytes;
                if (id) verify_q6_output(src,input,y,n,s);
                else matmul(Encoding::Q6_K,src,input,y,k,m,n,s);
            });
        break;
    }

    // Two common routes and six private routes per token. The down
    // projection consumes the actual output of the fused gate/up kernel.
    Routes routes[3]{};
    for (int i=0;i<3;++i) for (int j=0;j<8;++j) routes[i].ids[j]=j<2 ? j : 6*i+j;
    Buffer top(sizeof(routes)),hidden(3*8*512*sizeof(float));
    check(cudaMemcpyAsync(top.data(),routes,sizeof(routes),cudaMemcpyHostToDevice,s));
    bool have_hidden=false;
    constexpr std::pair<const char*,Encoding> probes[]={
        {"iq-gate",Encoding::IQ3_S},{"iq-down",Encoding::IQ3_S},
        {"iq-q4",Encoding::Q4_K},{"iq-iq4",Encoding::IQ4_XS}};
    for (const auto& [op,format]:probes) {
        const bool gate=std::string_view(op)=="iq-gate";
        const bool lift=format==Encoding::IQ3_S;
        if (!gate && !have_hidden) break;
        const int m=gate ? 512 : 2048,k=gate ? 2048 : 512,slots=gate ? 128 : 256;
        const size_t raw_pitch=m*row_bytes(format,k),packed_pitch=m*row_bytes(Encoding::IQ3_P,k);
        for (int layer=0;layer<qwen::blocks;++layer) {
            const auto prefix="blk."+std::to_string(layer)+".ffn_";
            const auto& a=model.find(prefix+(gate ? "gate_exps.weight" : "down_exps.weight"));
            const auto& b=gate ? model.find(prefix+"up_exps.weight") : a;
            if (encoding(a.type)!=format || a.type!=b.type) continue;
            if (a.dims!=std::vector<uint64_t>{uint64_t(k),uint64_t(m),256} || a.dims!=b.dims)
                throw std::runtime_error("unexpected IQ expert shape");
            Buffer raw(256*raw_pitch),packed(lift ? 256*packed_pitch : 0);
            load(a,raw.data(),20*raw_pitch,slots*raw_pitch);
            if (gate) load(b,raw.data()+slots*raw_pitch,20*raw_pitch,slots*raw_pitch);
            if (lift) pack_iq3s_tiles(raw.data(),packed.data(),256*4096,s);
            auto run=[&](int id,int offset,int n,float* y) {
                const auto pitch=lift && id ? packed_pitch : raw_pitch;
                auto* w=(lift && id ? packed : raw).data()+offset*pitch;
                direct_iq(lift && id ? Encoding::IQ3_P : format,w,gate ? w+slots*pitch : nullptr,
                          gate ? input : hidden.data<float>(),y,n,top.data<Routes>(),nullptr,s,0,lift || id);
            };
            if (gate) {
                run(0,0,3,hidden.data<float>());
                have_hidden=true;
            }
            for (int n:shapes) if (n==2 || n==3) {
                const int active=6*n+2;
                compare(layer,op,m,k,n,slots/active,n*8,
                        [&](int id,int i,float* y){ run(id,i*active,n,y); });
            }
            break;
        }
    }
}
} // namespace ae::bench
