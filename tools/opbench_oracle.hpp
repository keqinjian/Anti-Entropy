#pragma once
#include "core/binary_file.hpp"
#include "flash/quant.hpp"
#include "opbench_trial.hpp"
#include "planner/inspect.hpp"
#include "backends/qwen_ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>

namespace ae::bench {
// Independent of GPU packing, FP32 accumulation and prior kernels. Use
// the original shard at a fixed set of row/channel pairs, outside timing.
class FileProjection {
    const Tensor& tensor;
    BinaryFile file;
    std::vector<std::uint8_t> raw;
    std::vector<float> row;
public:
    FileProjection(const Model& model,const std::string& name)
        : tensor(model.find(name)),file(model.owner(name).path),
          raw(tensor.bytes/tensor.dims[1]/(tensor.dims.size()==3 ? tensor.dims[2] : 1)),
          row(tensor.dims[0]) {}

    double dot(int channel,int expert,std::span<const float> x) {
        using namespace flash::quant;
        const auto index=expert*tensor.dims[1]+channel;
        file.read(tensor.offset+index*raw.size(),raw.data(),raw.size());
        const auto* data=raw.data();
        const auto codec=std::ranges::find(codecs,tensor.type,&Codec::name);
        if (codec!=std::end(codecs)) {
            if (row.size()%codec->width || row.size()/codec->width*codec->bytes!=raw.size())
                throw std::runtime_error("unexpected reference row layout for "+tensor.name);
            for (size_t i=0;i<row.size();i+=codec->width)
                codec->decode(data+codec->bytes*(i/codec->width),row.data()+i);
        } else if (tensor.type=="BF16") {
            for (size_t i=0;i<row.size();++i) row[i]=std::bit_cast<float>(uint32_t(read16(data+2*i))<<16);
        } else if (tensor.type=="F16") {
            for (size_t i=0;i<row.size();++i) row[i]=scale(data+2*i);
        } else if (tensor.type=="F32") {
            std::memcpy(row.data(),data,raw.size());
        } else throw std::runtime_error("no independent reference for "+tensor.type);
        double sum=0;
        for (size_t i=0;i<row.size();++i) sum+=double(x[i])*row[i];
        return sum;
    }
};

struct Oracle {
    static constexpr int count=96;
    struct Point { size_t index; double expected; };
    Point points[count];

    Oracle(const Model& model,int layer,const char* weight,const float* x,int k,int m,int n,
           cudaStream_t stream,const cuda::Routes* routes=nullptr,bool gated=false) {
        const auto root="blk."+std::to_string(layer)+".";
        FileProjection projection(model,root+weight+".weight");
        std::optional<FileProjection> up;
        if (gated) up.emplace(model,root+"ffn_up_exps.weight");
        const auto selected=routes ? read(routes,n/8,stream) : std::vector<cuda::Routes>{};
        const auto inputs=read(x,size_t(gated?n/8:n)*k,stream);
        for (int j=0;j<count;++j) {
            const int r=j==0 ? 0 : j==1 ? n-1 : (1013*j+97*layer)%n;
            const int c=(j*4051+layer*17)%m;
            const int e=routes ? selected[r/8].ids[r%8] : 0;
            const auto input=std::span(inputs).subspan(size_t(gated?r/8:r)*k,k);
            double y=projection.dot(c,e,input);
            if (up) y=y/(1.+std::exp(-y))*up->dot(c,e,input);
            points[j]={size_t(r)*m+c,y};
        }
    }

    double relative(std::span<const float> out) const {
        double err=0,ref=0;
        for (auto [i,y]:points) {
            const auto d=out[i]-y;
            err+=d*d;
            ref+=y*y;
        }
        return std::sqrt(err/std::max(ref,1.e-60));
    }
};
} // namespace ae::bench
