#pragma once
#include "execution/proposal.hpp"
#include "execution/qwen_pipeline.hpp"
#include <cstdio>
#ifdef AE_DFLASH_PROBE
#include "execution/dflash.hpp"
#endif
#ifdef AE_DFLASH_CUDA
#include "execution/dflash_cuda.hpp"
#include "model/stq.hpp"
#endif

namespace ae::qwen::detail {

// Only the target owns history and rollback. The model lives for one runtime,
// while its verification schedule starts afresh on every request.
class DFlashWindow {
    std::array<int,7> ids_;
#ifdef AE_DFLASH_CUDA
    std::unique_ptr<draft::DFlashCuda> gpu_;
#endif
#ifdef AE_DFLASH_PROBE
    std::filesystem::path probe_;
#endif
public:
    std::array<float,7> margins() const {
#ifdef AE_DFLASH_CUDA
        if (gpu_) return gpu_->margins();
#endif
        return {};
    }
    bool enabled() const {
#ifdef AE_DFLASH_CUDA
        return bool(gpu_);
#else
        return false;
#endif
    }

    explicit DFlashWindow(const ExecutionPlan& plan) {
#ifdef AE_DFLASH_PROBE
        probe_=plan.draft.probe;
#endif
#ifdef AE_DFLASH_CUDA
        if (plan.draft.device())
            gpu_=std::make_unique<draft::DFlashCuda>(stq::Container(plan.draft.cuda),
                plan.stages.front().device,true,plan.draft.host_tables);
#endif
    }

    void arm(Readout& read) const {
#ifdef AE_DFLASH_CUDA
        if (gpu_ && gpu_->pipeline()) read.ahead=gpu_.get();
#endif
    }
    void accept(int kept) const {
#ifdef AE_DFLASH_CUDA
        if (gpu_) gpu_->accept(kept);
#endif
    }

    std::span<const int> propose(Pipeline& session,const draft::BlockSchedule& schedule,
                                 std::span<const int> history,std::size_t left,bool eligible) {
        // The last id has been emitted but has no target tap yet.
        const auto pos=history.size()-1;
        if (session.capturing_taps()) {
#ifdef AE_DFLASH_PROBE
            if (!probe_.empty()) {
                if (!eligible || left<8)
                    throw std::invalid_argument("DFlash2 probe requires greedy text, --lookup 7 and at least 9 output tokens");
                auto taps=session.tap_inputs();
                auto rows=std::min<std::size_t>(TapLayout::window,pos);
                if (!rows || taps.size()!=rows*TapLayout::stride) throw std::runtime_error("incomplete DFlash2 prompt taps");
                draft::DFlash model{stq::Container(probe_)};
                ids_=model.propose(taps,int(pos-rows),history.back());
            }
#endif
            session.dump_taps(history.back());
#ifdef AE_DFLASH_PROBE
            if (!probe_.empty()) return ids_;
#endif
        }
#ifdef AE_DFLASH_CUDA
        if (gpu_ && eligible && schedule.ready(pos,left)) {
            if (!schedule.batches) gpu_->reset();
            const auto taps=session.device_taps();
            // Restored prefixes retain target state but not draft features. Start
            // the draft KV at the absolute position of the freshly computed suffix.
            const auto rows=std::min(pos-schedule.through,taps.size()/TapLayout::stride);
            if (!rows) return {};
            ids_=gpu_->propose(taps.last(rows*TapLayout::stride).data(),int(rows),int(pos-rows),history.back(),session.tap_stream());
            return ids_;
        }
#endif
        return {};
    }
};
} // namespace ae::qwen::detail
