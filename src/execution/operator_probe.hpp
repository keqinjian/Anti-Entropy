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
#ifdef AE_QWEN_OBSERVE
// Read-only eager trace. Unlike OperatorProbe::active, this never changes
// path eligibility. No captured graph, grouped lane, helper or long tile.
struct QwenDiagnosticProbe {
    inline static thread_local QwenDiagnosticProbe* active=nullptr;
    virtual ~QwenDiagnosticProbe()=default;
    virtual void layer_enter(int layer,int start,int n,const Workspace&,cudaStream_t)=0;
    virtual void mixed(int layer,int n,bool ffn,const Workspace&,cudaStream_t)=0;
    virtual void attended(int layer,int start,int n,const Workspace&,const Context&,cudaStream_t)=0;
    virtual void routes(int layer,int n,const Workspace&,cudaStream_t)=0;
    virtual void layer_end(int layer,int n,const Workspace&,cudaStream_t)=0;
};
#endif
}
