#pragma once
#include "codec/policy.hpp"
#include "codec/kv.hpp"
#include "codec/expert_demand.hpp"
#include "codec/transfer_mode.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include "execution/sampling.hpp"
#include "execution/draft_confidence.hpp"
#include "model/qwen_text.hpp"
#include "planner/inspect.hpp"
#include "planner/stage_profile.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ae::draft { struct ProjectDraft; }
namespace ae { struct JsonSchema; }

namespace ae::qwen {
// At 32 rows dense prefill uses another reduction order. A speculative
// window includes the known input row as well as its guesses.
inline constexpr unsigned max_verify_rows=31;
#ifdef AE_SOLO_JOURNAL
inline constexpr unsigned lookup_limit=max_verify_rows-1;
#else
inline constexpr unsigned lookup_limit=8;
#endif

// Model constructors may stop before a generation result can be returned.
struct LoadCancelled : std::exception {
    const char* what() const noexcept override { return "weight loading cancelled"; }
};

struct ContextOverflow : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

inline void check_context(std::size_t input, unsigned output, unsigned capacity) {
    if (!input || !output) throw std::invalid_argument("Input and output budgets must be positive.");
    if (input > capacity || output > capacity - input)
        throw ContextOverflow("Requested token count exceeds the context window of " +
            std::to_string(capacity) + " tokens (input " + std::to_string(input) +
            " + requested output " + std::to_string(output) + ").");
}

enum class Dispatch { automatic, eager, graph };

enum class PleSource { automatic, file, map };

enum class Residency { automatic, prefix, lru };

// KV precision is independent of the projection arithmetic policy.
enum class KvFormat { f32, f16, fit, i8, fit_i8, prefix8, adaptive };
inline constexpr std::array kv_formats{"f32","f16","fit","i8","fit-i8","prefix8","adaptive"};

constexpr const char* kv_format_name(KvFormat mode) { return kv_formats[unsigned(mode)]; }
inline KvFormat parse_kv_format(std::string_view name) {
    for (unsigned i=0;i<kv_formats.size();++i)
        if (name==kv_formats[i]) return KvFormat(i);
    throw std::invalid_argument("--kv-format expects f32, f16, i8, prefix8, fit, fit-i8 or adaptive");
}

inline constexpr int default_boost_prefix=16;

struct Request {
    KvFormat kv_format=KvFormat::f32;
    MatmulMode matmul=MatmulMode::strict;
    PleSource ple_source=PleSource::automatic;
    Residency residency=Residency::automatic;
    std::string prompt;
    std::vector<int> ids;
    std::vector<Message> messages;
    std::vector<std::string> tools;
    std::string principal="local";
    bool preserve_thinking=false, prefix_cache=false;
    unsigned history_repair=0; // Max canonical assistant rows to recalculate before the next turn.
    unsigned mtp=0, lookup=0, parallel=1;
    bool adaptive_mtp=false, mtp_cost=false, batch_verify=false, share_prefix=true;
    bool plain=false, compact=true, plan_only=false, cpu_sampling=false;
    bool cpu_int8=false; // Experimental Flash CPU projection precision; opt in when loading.
    Dispatch dispatch=Dispatch::automatic;
    Effort effort=Effort::off;
    unsigned cpu_experts=0, split=0;
    unsigned stream_owner=0; // 1-based GPU grant for streamed experts, 0 lets the planner choose.
    bool prefill_helper=false;
    uint64_t projection_cache=0;  // retained matrix views per device, in bytes
    bool serial_attention=false, serial_experts=false, replay=false, sgemm=false, batch_decode=false;
    unsigned max_tokens=64, context=2048, window=256, prefill_slice=64, kv_pool_tokens=0;
    Sampling sampling;
    uint64_t flash_checkpoint_bytes=0; // Host cap for one suspended Flash sequence.
    std::filesystem::path flash_draft;
    bool flash_turn_cache=false; // Opt-in: shorten the last prefill tile for chat rewind.
    CodecPolicy codec_policy=CodecPolicy::baseline;
    codec::TransferMode handoff=codec::TransferMode::serial;
    Goal goal=Goal::balanced;
    std::vector<unsigned> prefill_cuts; // Optional exclusive layer ends in helper order.
    bool park_refills=false; // Let a lone cached suffix yield between layer groups.
    bool flash_ahead=false; // Preview the next verified batch on the idle front stage.
    bool auto_codec=false; // Boost may select a layout when no codec was specified.
    std::vector<unsigned> stage_cuts; // Exclusive Qwen4 layer ends in GPU grant order, excluding the last stage.
    std::shared_ptr<const JsonSchema> json_schema;
    bool fast_attention=false; // Tiled GDN and FP16 sparse attention, prefill only.
    int boost_prefix=default_boost_prefix; // Protected layers before mixed prefill switches to its tail recipe.
};

struct Completion {
    std::vector<int> generated; // Includes the terminal token, if sampled.
    std::string reason;
    unsigned prompt_tokens=0, cached_tokens=0;
    unsigned kv_reserved_tokens=0, kv_evicted_tokens=0;
    double kv_wait_ms=0, decode_ple_ms=0;
    // Each uncached prompt token contributes one row per routed layer.
    // Count the kernel selected for the whole tile, including packed peers.
    struct ExpertRows { uint64_t fp32=0, f16=0, i8=0, i8x2=0, i8x3=0, i8x4=0, flash_iq=0; } prefill_experts;
    uint64_t flash_iq_down_rows=0; // Subset of Flash IQ gate/up rows also using IQ MMA for Down.
    // One row per physical projection: output only for Qwen4, QKV/Z and output
    // for Flash. Count each input row once regardless of the number of products.
    struct ProjectionRows { uint64_t fp32=0, f16=0, f16x2=0, q8_digits=0, q8_block32=0; } prefill_dense;
    uint64_t qsa_interval_rows=0; // One per screened query per layer, including full FP32 retries.
    struct Transfer {
        bool decoding_on_arrival=false;
        uint64_t bytes=0, wire=0;
        double send_ms=0, receive_ms=0, copy_ms=0;
        std::vector<double> helper_ms;
        unsigned window=0, relay_tokens=0;
        double relay_ms=0; // One overlapped transfer, excluding any primary-only tail.
        double ple_read_ms=0; // Sparse table reads are included in the first stage.
        std::vector<double> stage_ms; // Wall times overlap across devices.
    } prefill_relay;
    uint64_t cpu_picks=0, expert_prefetch=0, expert_shadow=0, expert_down_hits=0;
    uint64_t cpu_gate_batches=0, cpu_gate_late=0; // Raw gate/up submissions and late expert pairs.
    using HostTraffic=codec::HostTraffic;
    HostTraffic host_experts;
    struct PanelTraffic { uint64_t bytes=0,reuse=0,promoted=0; } panels;
    std::vector<std::pair<unsigned,unsigned>> prefill_chunks; // (rows, consecutive steps)
    void note_prefill(unsigned rows) {
        if (prefill_chunks.empty() || prefill_chunks.back().first!=rows) prefill_chunks.emplace_back(rows,1);
        else ++prefill_chunks.back().second;
    }
    unsigned shared_prefix_tokens=0, packed_prefill_tokens=0, wave_prefill_tokens=0, coalesced_tokens=0, coalesced_rows=0;
    // One turn per reader. Each writer counts its own target rows, including rejected guesses.
    unsigned mixed_turns=0, mixed_prefill_tokens=0, mixed_decode_rows=0;
    unsigned proposed=0, accepted=0, verified_batches=0, replayed=0, repaired=0;
    // Draft forwards include unused forecasts. Verification counts only rows
    // submitted together, including the pending row, never target-only steps.
    unsigned drafted=0, verified_rows=0, screened_rows=0;
    draft::ConfidenceLedger confidence;
    draft::DraftCost draft_cost;
    unsigned verify_two=0, verify_three=0;
    void note_verification(unsigned rows) {
        verify_two+=rows==2;
        verify_three+=rows==3;
        ++verified_batches;
        verified_rows+=rows;
    }
    // Subset of verified_batches. A full hit also counts as a first hit.
    struct FlashTriple {
        unsigned batches=0,first=0,both=0;
        void add(int bonus,int third) {
            ++batches;
            first+=bonus>=0;
            both+=third>=0;
        }
        bool operator==(const FlashTriple&) const = default;
    } flash_triple;
    // A promoted front contributes two RT picks to ordinary drafts. The
    // pair counters classify the source batch, not the three-row front.
    struct FlashAhead {
        unsigned chains=0,drafted=0,attempts=0,reused=0,early=0;
        unsigned pair_chains=0,pair_attempts=0,pair_reused=0,promoted=0;
        unsigned initial=0,depth=0;
        uint64_t layers=0; // Includes both reused and discarded front work.
    } flash_ahead;
    unsigned lookup_proposed=0, lookup_accepted=0, lookup_batches=0;
    unsigned joint_batches=0, joint_proposed=0, joint_accepted=0, pipelined_tokens=0;
    // Matching IDs in the selected completed history, excluding in-flight sharing.
    unsigned history_common_tokens=0;
    struct DocumentPrefix {
        unsigned restored_tokens=0,retained_tokens=0;
        uint64_t relay_bytes=0; // Bytes carried in unused helper residual slots.
    } document_prefix;
    unsigned history_recomputed=0;
    double history_repair_ms=0;
    unsigned history_gap_tokens() const {
        return history_common_tokens>cached_tokens?history_common_tokens-cached_tokens:0;
    }
    double load_ms=0, prompt_ms=0, first_ms=0, decode_ms=0, scheduler_ms=0;
    uint64_t row_reads=0, row_hits=0, expert_bytes=0, expert_prefill=0, expert_misses=0, expert_layers=0;
    uint64_t expert_host_hits=0; // Packed bytes uploaded from retained Flash host slots.
    // Cold route misses and later decode often have different costs.
    struct Warmup {
        unsigned steps=0;
        double ms=0;
        uint64_t uploads=0;
    } decode_warmup;
    uint64_t expert_device_layers=0; // Layer steps that routed directly to a complete GPU directory.
    struct Checkpoint {
        unsigned position=0, completed_layers=0, committed_tokens=0;
        uint64_t bytes=0;
        unsigned prefill_pauses=0, decode_pauses=0;
        uint64_t saved_bytes=0, restored_bytes=0;
        unsigned cuts=0;
        uint64_t cut_bytes=0, rewind_bytes=0;
        double save_ms=0, restore_ms=0, max_wait_ms=0;
    } flash_checkpoint;
};

using ::ae::StageInfo;
struct Plan {
    std::string_view variant="custom";
    bool mixed=false;
    int resident;
    bool graph;
    uint64_t device_bytes, workspace, host_weights, pinned, expert_h2d, ple_h2d;
    uint64_t effective_vram=0, effective_ram=0; // Single-device grant at plan time, before allocation.
    unsigned window, slots, parallel, context;
    uint64_t per_lane_bytes;
    uint64_t kv_pool_bytes=0, attention_scratch_bytes=0, projection_cache_bytes=0;
    uint64_t hc_verify_bytes=0; // Included in the projection cache.
    uint64_t iq_lift_bytes=0,iq_mma_bytes=0,q5_verify_bytes=0;
    uint64_t dflash_reserve=0;
    uint64_t measured_prefill_bytes=0;
    double saved_window_us=0, saved_verify_us=0;
    uint64_t winner_bytes=0;    // Also included in the projection cache.
    unsigned kv_pool_tokens=0, decode_extra_slots=0;
    uint64_t mapped_weights=0, mapped_embedding=0; // Both included in pinned bytes.
    uint64_t file_embedding=0, embedding_staging=0; // Included in disk and pinned bytes respectively.
    unsigned elastic_slots=0, preload_layers=0, adaptive_layers=0;
    unsigned cpu_gate_slots=0, cpu_gate_workers=0; // Host budget. Only single-row offload reserves bank slots.
    unsigned cpu_upload_workers=0; // Dedicated packing workers, excluded from cpu_gate_workers.
    unsigned expert_down_slots=0; // Only the Down projection, excluded from decode_extra_slots.
    uint64_t prefill_buffer_bytes=0, pinned_peak=0, peak_host_bytes=0;
    uint64_t document_bytes=0; // Pageable snapshots included in peak_host_bytes.
    unsigned document_slots=0;
    bool batch_decode, prefix_cache, sgemm=false;
    unsigned kv_layers=0, kv_half_layers=0, kv_i8_layers=0;
    bool kv_prefix8=false, kv_prefix16=false;
    unsigned kv_replica_begin=0, kv_replica_end=0; // Second physical copy, in KV-bank ordinals.
    unsigned kv_capacity=0; // Physical positions across lanes, or context for unpadded banks.
    uint64_t expert_cache_bytes=0, expert_full_bytes=0, expert_work_bytes=0;
    KvStorage kv_storage(unsigned layer) const {
        if (layer>=kv_layers-kv_i8_layers) return kv_prefix8 ? KvStorage::prefix8 : KvStorage::i8;
        if (layer<kv_layers-kv_i8_layers-kv_half_layers) return KvStorage::f32;
        return kv_prefix16 ? KvStorage::prefix16 : KvStorage::f16;
    }
    // Used by uniform layouts. Mixed plans have their own per-layer offsets.
    KvStorage kv_storage() const {
        if (kv_prefix8) return KvStorage::prefix8;
        return kv_i8_layers ? KvStorage::i8 : kv_half_layers ? KvStorage::f16 : KvStorage::f32;
    }
    const char* kv_description() const {
        if (kv_prefix8 && kv_i8_layers==kv_layers) return "prefix8";
        if (!kv_half_layers && !kv_i8_layers) return "f32";
        if (kv_i8_layers==kv_layers) return "i8";
        return kv_half_layers==kv_layers ? "f16" : "mixed";
    }
    unsigned mtp=0, lookup=0;
    bool adaptive_mtp=false, mtp_cost=false, duplex=false, share_prefix=false;
    uint64_t disk_weights, ple_mapping_bytes=0, ple_cache_bytes=0;
    std::vector<StageInfo> stages;
    std::optional<StageInfo> prefill_helper;
    std::vector<StageInfo> extra_helpers;
    std::vector<double> helper_work; // Prefix sums in equivalent layer units, before device scaling.
    std::vector<unsigned> helper_limits; // Last legal cut for each helper's arithmetic.
    bool parallel_load=false;
    MatmulMode matmul=MatmulMode::strict;
    uint64_t flash_checkpoint_bytes=0; // Included in workspace.
    uint64_t flash_draft_bytes=0;
    unsigned flash_rt_max_proposals=0;
    bool flash_packed_experts=false;
    bool cpu_int8=false;
    bool flash_ahead=false;
    // Stages own the canonical state. Nonzero cuts borrow the resident
    // overlap for the cold pipeline or the two simultaneous writers.
    unsigned flash_prefill_split=0;
    std::array<unsigned,2> flash_duet_splits{};
    uint64_t flash_preload_bytes=0; // Expert bytes populated before the first request.
    CodecPolicy codec_policy=CodecPolicy::baseline;
    codec::TransferMode handoff=codec::TransferMode::serial;
    Goal goal=Goal::balanced;
    std::string codec_decision;
    bool flash_parallel_decode=false;
    bool flash_turn_cache=false;

    // Split full relay windows only. Keep the final partial tile intact
    // so a narrow tail cannot switch reduction paths or move the document boundary.
    unsigned helper_floor=0;
    unsigned helper_step(unsigned tokens) const {
        if (!helper_floor) return window;
        const unsigned links=1+unsigned(extra_helpers.size());
        unsigned step=helper_floor;
        // On the widest tile, aim to spend at most a tenth of the
        // pipeline on fill and drain (nine complete tiles per link).
        while (step<window) {
            const auto waves=step==helper_floor?6*(links+1):18*links;
            if (tokens<=step*waves) break;
            step*=2;
        }
        return step;
    }

    unsigned helper_minimum(bool decoding) const {
        // Idle: the pipeline must pay for filling and draining. When another
        // lane decodes, the helper can make progress outside the primary turn.
        const auto idle=helper_floor ? 2*window : 4*window;
        if (!decoding || !prefill_buffer_bytes || parallel<2) return idle;
        return std::min(idle,std::max(4096u,2*window));
    }
};

// Spans are borrowed only for the duration of each callback. Tracing is opt-in.
struct Callbacks {
    std::function<void(std::string_view)> emit;
    std::function<bool()> cancelled;
    std::function<void(const Plan&)> on_plan;
    std::function<void(std::span<const int>)> on_input;
    std::function<void(std::span<const float>,int)> on_sample;
    std::function<void(bool)> on_kv_wait;
    // Prompt size, reused prefix, and committed input cursor (including prefix).
    std::function<void(size_t,size_t,size_t)> on_prefill;
    // Flash may drain the current pipeline before yielding at a checkpoint.
    // The scheduler must reacquire exclusive use before returning, even on cancellation.
    std::function<bool(unsigned)> should_pause;
    std::function<void()> yield;
    // Optional earlier handoff within the first tile (completed layers, tile rows).
    std::function<bool(unsigned,unsigned)> should_pause_layer;
    // Default to a single prefill handoff for existing SDK callers.
    unsigned flash_prefill_pauses=1;
    // Match the peer's prefill tiles even if this writer runs alone.
    bool flash_duet_window=false;
    // Called between emission and consuming the last sampled token.
    std::function<bool(unsigned)> should_pause_decode;
    // A serialized Flash server can revoke the new prefix at final validation.
    // Consume this hook before releasing the runtime to its next owner.
    std::function<void()>* discard_flash_prefix=nullptr;
    draft::ProjectDraft* project_draft=nullptr; // Borrowed for one verified text request.
};

struct ExecutionPlan;
namespace detail { struct CodecTrial; }

// Up to parallel requests share weights and expert slots. Each request owns
// its own state. A call beyond the declared capacity is rejected.
// The model container must outlive the runtime. Per-call options select input,
// sampling and output limit. Placement and context are fixed at construction.
class Runtime {
    friend struct detail::CodecTrial;
    friend Completion generate(const Model&,const Host&,const Limits&,const Request&,const Callbacks&);
    Runtime(ExecutionPlan&&,const Model&,const Host&,const Limits&,const Request&);
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    Runtime(const Model&,const Host&,const Limits&,const Request&,const Callbacks& = {});
    ~Runtime();
    size_t input_tokens(const Request&) const;
    Completion run(const Request&,const Callbacks& = {});
};

size_t count_input_tokens(const Model&,const Request&);
Completion generate(const Model&,const Host&,const Limits&,const Request&,const Callbacks&);
}
