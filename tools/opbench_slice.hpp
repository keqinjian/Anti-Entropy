#pragma once
#include "core/binary_file.hpp"
#include "opbench_bunny.hpp"
#include "opbench_iq.hpp"
#include "opbench_verify.hpp"
#include <memory>
#include <set>

namespace ae::bench {

// A small GPU should be able to measure its kernels without ever admitting
// the whole model. Read just the embedding rows used by the public workload.
inline void embedding_slice(const Model& model,std::span<const int> ids,float* residual,
                            const cuda::Stream& stream) {
    constexpr auto name="token_embd.weight";
    const auto& t=model.find(name);
    const auto type=cuda::encoding(t.type);
    const auto stride=cuda::row_bytes(type,qwen::width);
    std::vector<int> rows(ids.begin(),ids.end()),indices;
    std::ranges::sort(rows);
    rows.erase(std::unique(rows.begin(),rows.end()),rows.end());
    if (t.dims!=std::vector<uint64_t>{qwen::width,qwen::vocab} || t.bytes!=qwen::vocab*stride ||
        rows.front()<0 || rows.back()>=qwen::vocab)
        throw std::runtime_error("expected Qwen4 35B embeddings");
    BinaryFile file(model.owner(name).path);
    std::vector<std::byte> data(rows.size()*stride);
    for (size_t i=0;i<rows.size();++i)
        file.read(t.offset+rows[i]*stride,data.data()+i*stride,stride);
    for (int id:ids) indices.push_back(int(std::lower_bound(rows.begin(),rows.end(),id)-rows.begin()));
    cuda::Buffer table(data.size()),index(ids.size_bytes());
    check(cudaMemcpyAsync(table.data(),data.data(),data.size(),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(index.data(),indices.data(),ids.size_bytes(),cudaMemcpyHostToDevice,stream));
    cuda::decode_rows(type,table.data(),residual,qwen::width,index.data<int>(),int(ids.size()),8192,stream);
    stream.wait();
}

// The activation is a proxy after layer zero. Use the production four-way
// mixer and production tiled weights. Only the measured operator is timed.
inline void calibrate_slices(const Model& model,std::span<const int> ids,const std::set<int>& layers,
                             std::span<const int> shapes,int rounds,bool retain,bool both,int sm,bool iq_mma) {
    using namespace cuda;
    const int rows=int(ids.size());
    Stream stream;
    Buffer residual(ids.size()*8192*sizeof(float)),input(ids.size()*2048*sizeof(float));
    embedding_slice(model,ids,residual.data<float>(),stream);
    bool probed_iq=false;
    for (const int layer:layers) {
        const auto blk="blk."+std::to_string(layer)+".";
        auto load=[&](const char* key,const char* type,std::vector<uint64_t> dims) {
            const auto& t=model.find(blk+key+".weight");
            if (t.type!=type || t.dims!=dims) throw std::runtime_error("unexpected tensor: "+t.name);
            auto gpu=std::make_unique<Buffer>(t.bytes);
            std::vector<std::byte> bytes(t.bytes);
            BinaryFile(model.owner(t.name).path).read(t.offset,bytes.data(),bytes.size());
            check(cudaMemcpyAsync(gpu->data(),bytes.data(),bytes.size(),cudaMemcpyHostToDevice,stream));
            stream.wait();
            return gpu;
        };
        auto norm=load("hc_attn_norm","F32",{8192});
        auto down=load("hc_attn_down_inject","Q8_0",{8192,260});
        auto up=load("hc_attn_up","Q8_0",{256,8192});
        qwen::Mixer hc{norm->data<float>(),{down->data(),Encoding::Q8_0,8192,260},
                                          {up->data(),Encoding::Q8_0,256,8192}};
        BunnySweep sweep{layer,rows,rounds,stream,retain};
        for (int n:shapes) if (n<32) sweep.hc(hc,residual.data<float>(),n,true);
        const bool qsa=layer%4==3;
        const char* main=qsa?"attn_q":"attn_qkv_gate";
        const auto& type=model.find(blk+main+".weight").type;
        const bool iq=!probed_iq && !qsa && type=="Q5_K" && rows>=6 && std::ranges::min(shapes)<=3;
        if (!iq && type!="Q8_0") continue;

        constexpr int chunk=mix_q8_rows;
        Buffer scratch(qwen::Workspace(chunk).bytes);
        qwen::Workspace w(chunk,scratch.data());
        for (int i=0;i<rows;i+=chunk) {
            w.residual=residual.data<float>()+8192*i;
            w.x=input.data<float>()+2048*i;
            qwen::mixer(hc,w,stream,std::min(rows-i,chunk));
        }
        if (iq) {
            iq_slices(model,sweep,input.data<float>(),shapes,sm,iq_mma);
            probed_iq=true;
            continue;
        }
        const int m=qsa ? 8192 : 12288;
        auto weights=load(main,"Q8_0",{2048,uint64_t(m)});
        pack_q8_tiles(weights->data(),m,stream);
        qwen::Matrix a{weights->data(),Encoding::Q8x4,2048,m};
        const auto matches=[&](const char* key,const char* type) {
            return model.find(blk+key+".weight").type==type;
        };
        const bool verify=qsa ? matches("attn_k","Q8_0") && matches("attn_v","Q8_0") &&
                                 matches("indexer.q_proj","BF16") && matches("indexer.k_proj","BF16")
                               : matches("ssm_beta_alpha","Q8_0");
        if (verify && std::ranges::min(shapes)<=3) {
            // Only the matrices consumed by joined verification are resident.
            qwen::Layer view{};
            std::vector<std::unique_ptr<Buffer>> tails;
            auto tail=[&](const char* key,int height,Encoding type=Encoding::Q8_0) {
                auto& b=tails.emplace_back(load(key,type==Encoding::BF16?"BF16":"Q8_0",{2048,uint64_t(height)}));
                return qwen::Matrix{b->data(),type,2048,height};
            };
            if (qsa) {
                view.attention.q=a;
                view.attention.k=tail("attn_k",512);
                view.attention.v=tail("attn_v",512);
                view.attention.iq=tail("indexer.q_proj",512,Encoding::BF16);
                view.attention.ik=tail("indexer.k_proj",128,Encoding::BF16);
            } else {
                view.recurrent.qkvz=a;
                view.recurrent.ba=tail("ssm_beta_alpha",64);
            }
            w.x=input.data<float>();
            for (int n:shapes) if (n<=3) measure_verify(layer,n,view,w,stream,rounds,sm,&sweep);
        }
        if (std::ranges::max(shapes)<32) continue;
        sweep.q8(a,input.data<float>(),shapes,true);
        if (both) {
            sweep.retain=false;
            sweep.q8(a,input.data<float>(),shapes,true);
        }
        stream.wait();
    }
}
} // namespace ae::bench
