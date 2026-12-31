#pragma once
#include "core/binary_file.hpp"
#include "opbench_bunny.hpp"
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
                             std::span<const int> shapes,int rounds,bool retain,bool both) {
    using namespace cuda;
    const int rows=int(ids.size());
    Stream stream;
    Buffer residual(ids.size()*8192*sizeof(float)),input(ids.size()*2048*sizeof(float));
    embedding_slice(model,ids,residual.data<float>(),stream);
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
        if (std::ranges::max(shapes)<32) continue;

        constexpr int chunk=mix_q8_rows;
        Buffer scratch(qwen::Workspace(chunk).bytes);
        qwen::Workspace w(chunk,scratch.data());
        for (int i=0;i<rows;i+=chunk) {
            w.residual=residual.data<float>()+8192*i;
            w.x=input.data<float>()+2048*i;
            qwen::mixer(hc,w,stream,chunk);
        }
        const bool qsa=layer%4==3;
        const int m=qsa ? 8192 : 12288;
        auto weights=load(qsa?"attn_q":"attn_qkv_gate","Q8_0",{2048,uint64_t(m)});
        pack_q8_tiles(weights->data(),m,stream);
        qwen::Matrix a{weights->data(),Encoding::Q8x4,2048,m};
        sweep.q8(a,input.data<float>(),shapes,true);
        if (both) {
            sweep.retain=false;
            sweep.q8(a,input.data<float>(),shapes,true);
        }
        stream.wait();
    }
}
} // namespace ae::bench
