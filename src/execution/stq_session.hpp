#pragma once

#include "execution/qwen.hpp"
#include "execution/proposal.hpp"
#include "execution/stq_body.hpp"
#include "execution/stq_prefix.hpp"
#include "execution/dflash_cuda.hpp"
#include "execution/qwen_taps.hpp"
#include "backends/distribution.cuh"

namespace ae::stq {

using Backoff=draft::WindowSchedule::Backoff;
struct Verification {
    bool draft=false, variable=true, confidence=true;
    int rows=0;
    Backoff backoff=Backoff::adaptive;
};

struct Result {
    qwen::Completion completion;
    draft::BlockSchedule plan;
    draft::WindowSchedule schedule;
    int column_windows=0,short_windows=0,backoff_tokens=0,draft_reused=0;
    double proposal_ms=0,target_ms=0,commit_ms=0;
};

// One owner for the GPU stream and both KV histories. Token counting is
// read-only and does not take the generation slot.
class Session {
    static constexpr auto stride=qwen::TapLayout::stride;
    const stq::Container& file;
    int context,window;
    cuda::Stream stream;
    qwen::Tokenizer tok;
    stq::Body target;
    static_assert(cuda::draw_bytes>=8*cuda::rank_bytes);
    cuda::Buffer scratch{cuda::draw_bytes+8*sizeof(int)};
    cuda::Pinned top{8*(rank_limit+1)*sizeof(RankedToken)};
    std::unique_ptr<draft::DFlashCuda> draft_model;
    std::unique_ptr<qwen::detail::DraftTaps> features;
    stq::Prefix prefix;

    std::string principal;

    friend class WindowReadout;
public:
    Session(const Container&,int context,int window);
    size_t input_tokens(const qwen::Request&) const;
    Result run(const qwen::Request&,const Verification&,const qwen::Callbacks& = {});
};

} // namespace ae::stq
