#pragma once
#include "backends/memory.hpp"
#include "execution/qwen_tap_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

namespace ae::qwen::detail {

// Keep trial rows separate until the target accepts them.
class DraftTaps : private TapLayout {
    cuda::Pinned host_trial_;
    cuda::Buffer gpu_;
    std::vector<float> committed_;
    std::filesystem::path path_;
    int end_=0,valid_=0;

    // Mirror each accepted segment. Any suffix of at most one turn of
    // the ring is contiguous, even when the next verification wraps.
    void append(int start,const float* trial,int n,cudaStream_t stream) {
        const auto slot=start%window;
        const auto head=std::min(n,window-slot);
        for (int base:{0,window}) {
            auto* dst=gpu_.data<float>()+base*stride;
            cuda::check(cudaMemcpyAsync(dst+slot*stride,trial,head*stride*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            if (head<n)
                cuda::check(cudaMemcpyAsync(dst,trial+head*stride,(n-head)*stride*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        }
    }

    float* trial() const {
        return device() ? gpu_.data<float>()+2*window*stride : host_trial_.data<float>();
    }

public:
    DraftTaps(const std::filesystem::path& path,int rows,bool device)
        : host_trial_(device ? 0 : std::min(rows,window)*stride*sizeof(float)),
          gpu_(device ? device_bytes(rows) : 0),
          path_(path) {}

    bool device() const { return gpu_.data()!=nullptr; }
    float* device_trial() const { return device() ? trial() : nullptr; }
    void clear() { end_=valid_=0; committed_.clear(); }

    static void capture_into(float* dst,int layer,const float* x,int n,cudaStream_t stream,
                             cudaMemcpyKind kind=cudaMemcpyDeviceToDevice) {
        const int index=slot(layer);
        if (index<0) return;
        const int rows=std::min(n,window);
        cuda::check(cudaMemcpy2DAsync(dst+index*width,stride*sizeof(float),
                                      x+(n-rows)*width,width*sizeof(float),width*sizeof(float),rows,kind,stream));
    }

    void capture(int layer,const float* x,int n,cudaStream_t stream) {
        capture_into(trial(),layer,x,n,stream,device()?cudaMemcpyDeviceToDevice:cudaMemcpyDeviceToHost);
    }

    void accept(int end,int kept,cuda::Stream& stream) {
        const int rows=std::min(kept,window);
        if (end!=end_+kept || rows==window) clear();
        end_=end;
        if (device()) {
            append(end-rows,trial(),rows,stream);
            valid_=std::min(window,valid_+rows);
            return;
        }
        stream.wait();
        // Compact only once per full window, never shift a window per token.
        if (committed_.size()+rows*stride>2*window*stride)
            committed_.erase(committed_.begin(),committed_.end()-(window-rows)*stride);
        const auto* data=trial();
        committed_.insert(committed_.end(),data,data+rows*stride);
    }

    std::span<const float> device_inputs() const {
        return {gpu_.data<float>()+((end_-valid_)%window)*stride,valid_*stride};
    }

    std::span<const float> inputs() const {
        return std::span(committed_).last(std::min(committed_.size(),window*stride));
    }

    void dump(int anchor) const {
        if (path_.empty()) return;
        auto data=inputs();
        int rows=int(data.size()/stride);
        if (!rows) throw std::logic_error("DFlash2 requires a fresh prompt");
        const int32_t head[]={end_-rows,rows,anchor};
        std::ofstream out;
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.open(path_,std::ios::binary);
        out.write(reinterpret_cast<const char*>(head),sizeof(head));
        out.write(reinterpret_cast<const char*>(data.data()),data.size_bytes());
        out.close();
    }
};
}
