#pragma once
#include "execution/qwen_workspace.hpp"

namespace ae::qwen::detail {
// Borrow the live inputs on the caller's stream. Only the offline harness
// installs a probe, on a single eager lane. Do not retain device pointers.
struct OperatorProbe {
    inline static thread_local OperatorProbe* active=nullptr;
    // Trace the selected path without forcing eager replay or changing the math.
    inline static thread_local OperatorProbe* observer=nullptr;
    virtual void dispatch(int layer,int n,cuda::Encoding gate,cuda::Encoding down,
                          cuda::RoutedMath math,const char* storage,const char* impl) {}
    virtual void project(int layer,int start,int n,const Layer&,const Workspace&,const Context&,cudaStream_t) {}
    virtual void attended(int layer,int start,int n,const Layer&,const Workspace&,cudaStream_t) {}
    // Before grouping consumes the logits. A replay can change this layer's
    // expert path or adjust selections before the normal grouping pass.
    virtual void router(int layer,int n,const Workspace&,cuda::ExpertPath&,cudaStream_t) {}
    virtual void experts(int layer,int n,const Layer&,const Workspace&,cudaStream_t) {}
};
}
