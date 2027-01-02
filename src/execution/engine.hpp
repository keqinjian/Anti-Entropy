#pragma once
#include "execution/qwen.hpp"
#include <optional>

namespace ae {
// These fields describe the loaded architecture. A client-supplied alias
// changes only the public name; enabled features also depend on launch options.
struct ModelFeatures {
    std::string_view id;
    bool graded_reasoning, tools, vision;
    bool server=true;
    bool preserve_thinking=false; // Template default for prior assistant messages.
};
ModelFeatures features(const Model&);

using Request = qwen::Request;
using Completion = qwen::Completion;
using Callbacks = qwen::Callbacks;

// Intrinsic draft-head support, before planning for the available memory.
// Architecture metadata does not promise an executable backend in this build.
bool has_native_draft(const Model&,const Request&);

// A suggestion only. The caller opts in before planning, and keeps the
// resulting concrete recipe for the lifetime of the model.
std::optional<MatmulMode> boost_matmul(const Model&, const Host&, const Limits&, const Request&);

// A single submitter owns both lanes. Claim only after shape and memory
// checks. Each connection retires independently at a wave boundary.
struct Duet {
    Callbacks peer;
    std::function<std::optional<Request>()> partner;
    std::function<bool()> claim;
    // The writer confirms final accounting before a prefix is published.
    std::function<bool(unsigned,Completion)> finish;
    std::function<unsigned(unsigned)> short_rows;
    std::function<void(unsigned)> lend;
};

// Opt-in native selection. A set flag allows changing exactly that knob.
// Capacity, devices, thread limits, sampling and numerical precision stay fixed.
// Strategy selection requires the CUDA build; CPU CLI uses explicit settings.
struct Tuning {
    bool window=true, mtp=true, lookup=true, sgemm=true, batch=true, slice=true;
};
Request recommend(const Model&, const Host&, const Limits&, Request, Goal, Tuning = {});

Completion infer_once(const Model&, const Host&, const Limits&, const Request&, const Callbacks& = {});

// Resolve the architecture once. Token production stays inside the native
// implementation. An empty GPU grant selects the existing Flash Next CPU
// backend; CPU-only builds reject nonempty grants and other architectures.
// The model catalog must outlive the engine.
class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Engine(const Model&, const Host&, const Limits&, const Request&, const Callbacks& = {},
           const StageProfile* prior = nullptr);
    ~Engine();
    // Uses the loaded tokenizer and template, without reserving a generation lane.
    size_t input_tokens(const Request&) const;
    Completion run(const Request&, const Callbacks& = {});
#ifdef AE_CUDA
    Completion run_duet(Request, const Callbacks&, const Duet&);
#endif
};
}
