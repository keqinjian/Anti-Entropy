#pragma once
#ifdef AE_QWEN_OBSERVE
namespace ae::worker_timing {
// Inclusive submitter phases (not worker execution time). Reader and layer
// ledger own these counters, scoped to one calling thread and request.
inline thread_local double *dispatch=nullptr,*join=nullptr;
}
#endif
