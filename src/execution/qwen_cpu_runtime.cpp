#include "execution/qwen_cpu_runtime.hpp"
#include "execution/qwen_cpu_request.hpp"
#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>

namespace ae::qwen {
namespace {
std::size_t addressable(std::uint64_t bytes) {
    if (bytes>std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("CPU Qwen allocation exceeds address space");
    return std::size_t(bytes);
}
template<class T> auto storage(std::size_t n) {
    // KV and temporary activations are initialized before becoming visible;
    // do not fault/zero every future context page just to reserve the budget.
    return n ? std::make_unique_for_overwrite<T[]>(n) : std::unique_ptr<T[]>{};
}
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
// The published Qwen4 Q6/IQ3 layouts use the same byte-BPE dictionary
// contract (tools/gguf_qwen4.py). Check array metadata and encoded size
// before the tokenizer can materialize strings/merge tables. The reserve
// remains a conservative estimate, not an OS RSS enforcement mechanism.
void check_tokenizer_metadata(const Model& model) {
    if (model.parts.empty()) throw std::invalid_argument("CPU Qwen tokenizer model missing");
    const auto& primary=model.parts.front();
    const auto pre=primary.meta.find("tokenizer.ggml.pre");
    if (pre==primary.meta.end() || pre->second!="qwen4")
        throw std::invalid_argument("CPU Qwen requires the published Qwen4 tokenizer");
    constexpr std::uint64_t maximum=32*MiB;
    std::uint64_t total=0;
    auto check=[&](const char* name,std::uint32_t kind,std::uint64_t n,std::uint64_t width) {
        const auto found=primary.arrays.find(name);
        if (found==primary.arrays.end() || found->second.type!=kind || found->second.count!=n ||
            found->second.bytes<n*width || (kind!=8 && found->second.bytes!=n*width) ||
            found->second.bytes>maximum-total ||
            found->second.offset>std::numeric_limits<std::uint64_t>::max()-found->second.bytes)
            throw std::invalid_argument(std::string("CPU Qwen tokenizer array outside published shape/byte budget: ")+name);
        total+=found->second.bytes;
    };
    check("tokenizer.ggml.tokens",8,vocab,8);
    check("tokenizer.ggml.token_type",5,vocab,4);
    check("tokenizer.ggml.merges",8,247587,8);
}
CpuWeightReader::Stats difference(CpuWeightReader::Stats a,CpuWeightReader::Stats b) {
    return {a.file_bytes-b.file_bytes,a.file_reads-b.file_reads,a.resident_bytes-b.resident_bytes,
            a.ple_rows-b.ple_rows,a.ple_hits-b.ple_hits};
}
}

CpuTextPlan plan_cpu_text(const Model& model,const Host& host,const Limits& limits,
                          const Request& request,CpuTextOptions options) {
    validate_cpu_text_request(request);
    auto native_limits=limits;
    if (options.diagnostic_reserve_bytes)
        native_limits.ram=cpu_trial_available_ram(limits.ram,host.free_ram,options.diagnostic_reserve_bytes);
    if (!cpu::gqa_host_available(cpu::qwen_qsa_shape,options.gqa))
        throw std::invalid_argument("CPU Qwen requested GQA mode unavailable; use --gqa scalar");
    if (!options.input_bytes || options.input_bytes>std::size_t(std::numeric_limits<int>::max()/2))
        throw std::invalid_argument("CPU Qwen text-byte budget out of range");
    if (!request.ids.empty() || !request.prompt.empty() || !request.messages.empty()) validate_input(request);
    check_cpu_text_input(request,request.context,options.input_bytes);
    auto layout=CpuStateLayout(request.context,std::min(request.window,request.context));
    auto weights=bind_cpu_weights(model,request.context);
    check_tokenizer_metadata(model);
    if (options.staging_bytes<weights.storage.max_row_bytes)
        throw std::invalid_argument("CPU staging budget cannot hold the largest required encoded row");
    addressable(options.staging_bytes);
    CpuWeightMemory memory;
    memory.staging=options.staging_bytes;
    // Worker stacks and scratch are bounded separately from the packed
    // matrix. Conservative reserve, not a measured/OS-enforced RSS limit.
    memory.per_worker=16*MiB;
    // The existing tokenizer may allocate nodes, heap edges, rune offsets
    // and tokenization buffers per raw input byte. Price the explicit text
    // limit conservatively in addition to the inherited host reserve.
    memory.reserve+=std::uint64_t(options.input_bytes)*128;
    auto initial=[](CpuCoreResidency mode,std::uint64_t bytes) {
        switch (mode) {
        case CpuCoreResidency::stream: case CpuCoreResidency::fit: return std::uint64_t{0};
        case CpuCoreResidency::resident: addressable(bytes); return bytes;
        default: throw std::invalid_argument("invalid CPU weight residency");
        }
    };
    auto core=initial(options.core,weights.storage.core);
    auto experts=initial(options.experts,weights.storage.routed);
    if (experts>std::numeric_limits<std::uint64_t>::max()-core)
        throw std::invalid_argument("CPU resident weight extent overflow");
    memory.resident=core+experts;
    // Charge explicit forced residency before optional choices. Optional
    // core first: these projections are needed on every target pass.
    auto ram=cpu_ram_plan(host,native_limits,layout,memory,false,options.gqa);
    auto fit=[&](CpuCoreResidency mode,std::uint64_t bytes,std::uint64_t& grant) {
        if (mode==CpuCoreResidency::fit && bytes<=ram.available-ram.total &&
            bytes<=std::numeric_limits<std::size_t>::max()) {
            grant=bytes;
            memory.resident+=bytes;
            ram=cpu_ram_plan(host,native_limits,layout,memory,false,options.gqa);
        }
    };
    fit(options.core,weights.storage.core,core);
    fit(options.experts,weights.storage.routed,experts);
    Plan summary{};
    summary.variant=weights.variant;
    summary.parallel=1;
    summary.context=unsigned(layout.context());
    summary.window=unsigned(layout.window());
    summary.kv_layers=CpuStateLayout::kv_layers;
    summary.kv_capacity=summary.context;
    summary.per_lane_bytes=ram.state_bytes;
    summary.effective_ram=ram.available;
    summary.peak_host_bytes=ram.total;
    summary.host_weights=memory.resident;
    summary.workspace=ram.total-memory.resident;
    summary.disk_weights=weights.storage.required-memory.resident;
    summary.codec_decision=std::string("experimental CPU Qwen: packed core ")+(core?"resident":"streamed")+
        ", routed experts "+(experts?"resident":"streamed")+", sparse tables on demand";
    return {std::move(weights),std::move(ram),std::move(summary),options,core,experts};
}

struct CpuTextRuntime::Impl {
    CpuTextPlan plan;
    std::unique_ptr<float[]> states,working;
    std::unique_ptr<std::size_t[]> slots;
    std::unique_ptr<int[]> ids;
    std::unique_ptr<cpu::QsaHostCandidate[]> candidates;
    std::unique_ptr<std::uint8_t[]> staging,resident_core,resident_experts;
    Workers workers;
    CpuState state;
    CpuWeightReader reader;
    Tokenizer tokenizer;
    cpu::GdnStep gdn;
    std::atomic_flag running=ATOMIC_FLAG_INIT;
    mutable std::mutex traffic_mutex;
    CpuWeightReader::Stats last{};
    double loaded=0;

    void publish(CpuWeightReader::Stats traffic) {
        std::lock_guard lock(traffic_mutex); last=traffic;
    }

    Impl(const Model& model,CpuTextPlan p,Tokenizer tok,const Callbacks& cb)
        :plan(std::move(p)),states(storage<float>(plan.ram.state.floats())),
         working(storage<float>(plan.ram.workspace.floats())),
         slots(storage<std::size_t>(plan.ram.workspace.slots())),
         ids(storage<int>(plan.ram.workspace.ids())),
         candidates(storage<cpu::QsaHostCandidate>(plan.ram.workspace.candidates())),
         staging(storage<std::uint8_t>(addressable(plan.ram.weights.staging))),
         resident_core(storage<std::uint8_t>(addressable(plan.resident_core_bytes))),
         resident_experts(storage<std::uint8_t>(addressable(plan.resident_expert_bytes))),
         workers(plan.ram.cores),state(plan.ram.state,{states.get(),plan.ram.state.floats()}),
         reader(model,{staging.get(),addressable(plan.ram.weights.staging)},&workers,{},
                plan.weights.ple.index?&*plan.weights.ple.index:nullptr),
         tokenizer(std::move(tok)),gdn(cpu::gdn_host_step(plan.options.gdn_simd)) {
        if (cb.cancelled && cb.cancelled()) throw LoadCancelled();
        if (resident_core) reader.load_core(plan.weights,{resident_core.get(),addressable(plan.resident_core_bytes)},cb.cancelled);
        if (resident_experts) reader.load_experts(plan.weights,{resident_experts.get(),addressable(plan.resident_expert_bytes)},cb.cancelled);
    }
    CpuForwardScratch scratch(std::size_t rows) {
        auto& w=plan.ram.workspace;
        return w.bind(rows,{working.get(),w.floats()},{slots.get(),w.slots()},
                      {ids.get(),w.ids()},{candidates.get(),w.candidates()});
    }
};

CpuTextRuntime::CpuTextRuntime(const Model& model,const Host& host,const Limits& limits,
                               const Request& request,CpuTextOptions options,const Callbacks& cb) {
    auto start=Clock::now();
    if (request.plan_only) throw std::invalid_argument("use plan_cpu_text for a metadata-only CPU plan");
    if (cb.cancelled && cb.cancelled()) throw LoadCancelled();
    auto current=probe({});
    current.cores=std::min(host.cores,current.cores);
    current.free_ram=std::min(host.free_ram,current.free_ram);
    auto p=plan_cpu_text(model,current,limits,request,options);
    if (cb.on_plan) cb.on_plan(p.summary);
    if (cb.cancelled && cb.cancelled()) throw LoadCancelled();
    // Fail on malformed tokenizer or an over-context initial prompt before
    // allocating the large state/worker arenas and loading packed weights.
    Tokenizer tok(model.parts.front());
    if (tok.size()!=vocab) throw std::invalid_argument("unexpected Qwen4 CPU vocabulary size");
    if (!request.prompt.empty() || !request.ids.empty() || !request.messages.empty()) {
        const auto ids=encode(tok,request);
        check_context(ids.size(),request.max_tokens,p.summary.context);
    }
    if (cb.cancelled && cb.cancelled()) throw LoadCancelled();
    impl_=std::make_unique<Impl>(model,std::move(p),std::move(tok),cb);
    impl_->loaded=ms(start);
}
CpuTextRuntime::~CpuTextRuntime()=default;
const CpuTextPlan& CpuTextRuntime::plan() const { return impl_->plan; }
double CpuTextRuntime::load_ms() const { return impl_->loaded; }
std::size_t CpuTextRuntime::input_tokens(const Request& request) const {
    auto& x=*impl_;
    if (x.running.test_and_set(std::memory_order_acquire)) throw std::runtime_error("CPU Qwen runtime has one active lane");
    struct Unlock { std::atomic_flag& flag; ~Unlock(){flag.clear(std::memory_order_release);} } lock{x.running};
    validate_cpu_text_request(request);
    check_cpu_text_input(request,x.plan.summary.context,x.plan.options.input_bytes);
    const auto ids=encode(impl_->tokenizer,request);
    check_context(ids.size(),request.max_tokens,impl_->plan.summary.context);
    return ids.size();
}
Completion CpuTextRuntime::run(const Request& request,const Callbacks& cb) {
    auto& x=*impl_;
    if (x.running.test_and_set(std::memory_order_acquire)) throw std::runtime_error("CPU Qwen runtime has one active lane");
    struct Unlock {
        std::atomic_flag& flag;
        ~Unlock() { flag.clear(std::memory_order_release); }
    } lock{x.running};
    const auto before=x.reader.stats();
#ifdef AE_QWEN_OBSERVE
    auto* trace=observe::cpu_trace;
    std::optional<Callbacks> observed;
    if (trace) {
        observed=cb;
        observed->on_input=[&](auto ids) {
            trace->begin_run(ids);
            if (cb.on_input) cb.on_input(ids);
        };
    }
    const auto& callbacks=observed?*observed:cb;
#else
    const auto& callbacks=cb;
#endif
    auto forward=[&](std::span<const int> history,std::size_t rows,bool want,const auto& cancelled) {
#ifdef AE_QWEN_OBSERVE
        if (trace) trace->tile(history,history.size()-rows,rows);
#endif
        auto w=x.scratch(rows);
        return cpu_forward(x.reader,x.plan.weights,x.state,w,x.workers,history,rows,want,x.gdn,{},cancelled);
    };
    auto reset=[&]() noexcept { x.state.reset(); };
    try {
        auto out=cpu_cold_text(x.tokenizer,request,x.plan.summary.context,x.plan.summary.window,callbacks,forward,reset,
                               x.plan.options.input_bytes);
        const auto traffic=difference(x.reader.stats(),before);
        out.row_reads=traffic.ple_rows;
        out.row_hits=traffic.ple_hits;
        x.publish(traffic);
#ifdef AE_QWEN_OBSERVE
        if (trace) {
            if (out.reason=="stop" || out.reason=="length") trace->require_complete();
            trace->finish(out.reason);
        }
#endif
        return out;
    } catch (...) {
        x.publish(difference(x.reader.stats(),before));
        throw;
    }
}
CpuWeightReader::Stats CpuTextRuntime::last_traffic() const {
    std::lock_guard lock(impl_->traffic_mutex); return impl_->last;
}

} // namespace ae::qwen
