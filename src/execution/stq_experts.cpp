#include "execution/stq_experts.hpp"
#include "codec/stq_w18.cuh"
#include "core/read_view.hpp"
#include "model/stq.hpp"

namespace ae::stq {
namespace w18=cuda::w18;

Experts::Experts(const Container& file,int max_rows)
    : chunk_(std::clamp(max_rows,1,1024)),
      weights_(qwen4_w18(file).bytes),scratch_(w18::routed_scratch_bytes(chunk_)) {
    constexpr size_t bytes=sizeof(uint32_t)*w18::layer_words;
    const auto data=file.at("experts");
    const BinaryFile source(file.path());
    const ReadView::Source map(source);
    for (size_t i=0;i<data.bytes;i+=bytes) {
        const ReadView view(map,data.offset+i,bytes);
        cuda::check(cudaMemcpy(weights_.data()+i,view.data(),bytes,cudaMemcpyHostToDevice));
    }
}

void Experts::forward(int layer,const float* x,const cuda::Routes* top,float* routed,
                      int rows,cudaStream_t stream) const {
    const auto* base=weights_.data<uint32_t>()+size_t(layer)*w18::layer_words;
    for (int i=0;i<rows;i+=chunk_)
        w18::routed(base,x+i*w18::width,top+i,routed+i*w18::top_k*w18::width,
                    std::min(chunk_,rows-i),scratch_.data<float>(),stream);
}
}
