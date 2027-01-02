#pragma once
#include "execution/qwen_plan.hpp"
#include "backends/gdn.cuh"
#include "codec/verify_input.cuh"
#include <cstdlib>
#include <string_view>

namespace ae::qwen::detail {

// Resolve on the selected device before allocating weights or recording
// graphs. Per-launch decisions still depend on the actual row count.
struct StagePolicy {
    PrefillSchedule schedule;
    cuda::verify_input::Plan input;
    bool slot_mma,iq_quartets,iq_down_strip,iq_reuse,q5_dp4a;
    bool volta_decode,direct_slots,tiled_attention,fast_attention;
    int first_sparse_mma;
    enum class Tiles { off,volta,resident };
    Tiles tiles=Tiles::off;

    bool carry_pairs,draft_from_input,progressive,calibrate;
    float continuation_floor;

    StagePolicy(const Assignment& a,const Request& r)
        : schedule(prefill_schedule(r)),input(cuda::verify_input::plan(a.sm)) {
        const auto& m=a.memory;
        const auto mode=r.matmul;
        const bool whole=m.segment.begin==0 && m.segment.end==blocks;
        const bool resident=whole && !m.slots && m.resident==blocks;
        const bool owner=resident && !r.prefill_helper;

        slot_mma=stream_boost(mode,"AE_Q6_STREAM_MMA");
        iq_quartets=m.mixed && stream_boost(mode);
        iq_down_strip=a.sm>=80 && m.mixed && stream_boost(mode,"AE_IQ_DOWN_STRIP");
        iq_reuse=a.sm==75 && m.mixed && stream_boost(mode,"AE_TURING_IQ_REUSE");
        const auto* dp4a=a.sm==75 ? std::getenv("AE_TURING_Q5_DP4A") : nullptr;
        q5_dp4a=iq_quartets && (m.volta_decode(a.sm) || (dp4a && std::string_view(dp4a)=="1"));
        volta_decode=m.volta_decode(a.sm) || m.volta_stream(a.sm,mode,"AE_VOLTA_STREAM_HEAD");
        direct_slots=m.volta_stream(a.sm,mode,"AE_VOLTA_STREAM_DIRECT");
        if (owner && mode==MatmulMode::guarded && r.window==4096 && m.q6x4)
            tiles=a.sm==70 && !m.mixed ? Tiles::volta : Tiles::resident;

        // Fast attention starts at the dense transition, at latest after
        // two sparse layers. Both paths leave the persistent KV format intact.
        fast_attention=r.fast_attention;
        tiled_attention=(mode==MatmulMode::tiled || fast_attention) && cuda::gdn_block_supported();
        first_sparse_mma=fast_attention ? std::min(8,schedule.half_start) :
                         tiled_attention ? schedule.half_start :
                         mode==MatmulMode::guarded && a.sm>=80 ? 8 : blocks;

        carry_pairs=owner && a.sm==89 && a.graph && r.batch_verify;
        draft_from_input=owner && r.mtp && r.sgemm && (mode==MatmulMode::progressive || guarded_prefill(mode));
        const bool overlap=m.overlap_verify(a.sm,r);
        progressive=r.adaptive_mtp && a.graph && !r.replay && whole &&
                    (overlap || (resident && (a.sm==89 || volta_decode)) ||
                     m.volta_stream(a.sm,mode,"AE_VOLTA_STREAM_MTP"));
        const bool single=progressive && r.parallel==1;
        calibrate=single && r.mtp==2;
        continuation_floor=single && m.map_bytes && (overlap || m.volta_stream(a.sm,mode,"AE_VOLTA_STREAM_CUT"))
                           ? .80f : .30f;
    }
};

} // namespace ae::qwen::detail
