#pragma once

#include "execution/qwen_cpu_state.hpp"
#include "execution/qwen_cpu_reader.hpp"
#include "execution/qwen.hpp"

namespace ae::qwen {

// Private research runtime. Not registered in the public Engine or CLI:
// whole-model real-weight / cross-machine validation remains a release gate.
enum class CpuCoreResidency { stream, fit, resident };
struct CpuTextOptions {
    CpuCoreResidency core=CpuCoreResidency::fit;
    CpuCoreResidency experts=CpuCoreResidency::fit;
    std::uint64_t staging_bytes=8*MiB;
    std::size_t input_bytes=MiB; // explicit raw text limit, before tokenization
    bool gdn_simd=false;         // opt-in scalar-identical host candidate
};
struct CpuTextPlan {
    CpuWeights weights;
    CpuRamPlan ram;
    Plan summary;
    CpuTextOptions options;
    std::uint64_t resident_core_bytes=0,resident_expert_bytes=0;
};

// Metadata and resource planning only. Does not allocate tensor payloads,
// tokenizer, state or a worker pool. The Model outlives the resulting binding.
CpuTextPlan plan_cpu_text(const Model&,const Host&,const Limits&,const Request&,CpuTextOptions={});

class CpuTextRuntime {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    // Dedicated owner: callers can use probe_limited({}, limits.cores) to
    // constrain affinity before instantiation, as in the existing CLI. The
    // runtime also checks current host availability without widening it.
    // A dedicated owner keeps the Model alive and does not destroy an active runtime.
    CpuTextRuntime(const Model&,const Host&,const Limits&,const Request&,
                   CpuTextOptions={},const Callbacks& = {});
    ~CpuTextRuntime();
    CpuTextRuntime(const CpuTextRuntime&)=delete;
    CpuTextRuntime& operator=(const CpuTextRuntime&)=delete;
    const CpuTextPlan& plan() const;
    double load_ms() const;
    std::size_t input_tokens(const Request&) const;
    Completion run(const Request&,const Callbacks& = {});
    // Snapshot of the last finished (or failed) run, not live counters.
    // Raw file/resident traffic separate from CUDA transfer stats.
    CpuWeightReader::Stats last_traffic() const;
};

} // namespace ae::qwen
