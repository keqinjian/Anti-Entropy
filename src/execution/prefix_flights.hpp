#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

namespace ae::qwen::detail {

// Only unfinished windows participate. The scheduler owns all page leases;
// a waiter subscribes before taking a GPU turn and keeps its own KV pages.
class PrefixFlights {
public:
    struct Lane {
        unsigned slot;
        std::span<const int> pages;
    };
    class Window;
private:
    std::mutex mutex_;
    std::condition_variable changed_;
    static constexpr size_t max_lanes=8;
    std::array<Window*,max_lanes> slots_{};

public:
    class Window {
        PrefixFlights* group_=nullptr;
        Window* leader_=nullptr;
        Lane lane_{};
        std::string_view principal_;
        std::span<const int> ids_;
        unsigned begin_=0,frontier_=0,limit_=0,match_=0;
        unsigned copied_=0;
        std::exception_ptr error_;

        void release() {
            group_->slots_[lane_.slot]=nullptr;
            const bool producer=leader_==this;
            leader_=nullptr;
            if (!producer) return;
            for (auto*& w:group_->slots_) if (w && w->leader_==this) {
                w->error_=error_;
                w->leader_=nullptr;
                w=nullptr;
            }
            group_->changed_.notify_all();
        }

        // Called under the publication lock. Readers keep their input alive
        // while subscribed. Only split a complete, non-final next window.
        unsigned extend(unsigned end,unsigned panel) {
            const auto tile=end-begin_;
            if (end!=limit_ || ids_.size()<end+tile) return 0;
            const auto next=ids_.subspan(end,tile);
            const auto& slots=group_->slots_;
            std::array<unsigned,max_lanes> common{};
            for (size_t i=0;i<slots.size();++i) {
                auto* w=slots[i];
                if (!w || w->leader_!=this || w->match_!=end || w->ids_.size()<end+tile) continue;
                const auto other=w->ids_.subspan(end,tile);
                const unsigned same=unsigned(std::ranges::mismatch(next,other).in1-next.begin());
                // A complete match can continue for many more windows.
                // Preserve that opportunity between two readers as well.
                if (same==tile) return 0;
                if (same<panel) continue;
                common[i]=same/panel*panel;
                for (size_t j=0;j<i;++j)
                    if (common[j]==common[i] && std::ranges::equal(other,slots[j]->ids_.subspan(end,tile)))
                        return 0;
            }
            // One extra fence. Maximize rows saved, independent of slot order.
            unsigned width=0,saved=0;
            for (auto n:common) if (n) {
                const auto rows=n*unsigned(std::ranges::count_if(common,[&](auto x){return x>=n;}));
                if (rows>saved || (rows==saved && n>width)) { width=n; saved=rows; }
            }
            if (!width) return 0;
            limit_=end+width;
            for (size_t i=0;i<slots.size();++i)
                if (common[i]>=width) slots[i]->match_=limit_;
            return width;
        }
    public:
        Window()=default;
        Window(const Window&)=delete;
        ~Window() {
            if (!group_) return;
            std::lock_guard lock(group_->mutex_);
            if (leader_) release();
        }

        // No value elects this caller as producer. A reader receives the
        // copied row count, or zero if the producer left before publication.
        std::optional<unsigned> join(PrefixFlights& flights,Lane lane,std::string_view principal,
                                     std::span<const int> ids,unsigned begin,unsigned count,unsigned tile,
                                     const auto& cancelled,std::unique_lock<std::mutex>* helper=nullptr,
                                     bool same_start=false) {
            std::unique_lock lock(flights.mutex_);
            group_=&flights;
            lane_=lane;
            principal_=principal;
            ids_=ids;
            frontier_=begin_=begin;
            for (auto* w:flights.slots_) {
                if (!w || w->leader_!=w || w->begin_<begin || principal.empty() || w->principal_!=principal) continue;
                // A live writer cannot yield to an unbounded KV catch-up copy.
                if (same_start && w->begin_!=begin) continue;
                const unsigned same=unsigned(std::ranges::mismatch(ids,w->ids_.first(w->limit_)).in1-ids.begin());
                const unsigned end=same/tile*tile;
                if (end>std::max(w->frontier_,match_)) {
                    match_=end;
                    leader_=w;
                }
            }
            flights.slots_[lane.slot]=this;
            if (!leader_) {
                leader_=this;
                // Reserve only for a producer. Publish its exact span under
                // the same lock, before a late reader can see this window.
                const bool extended=helper && helper->try_lock();
                limit_=extended?unsigned(ids.size()/tile*tile):begin+count;
                return std::nullopt;
            }
            while (!flights.changed_.wait_for(lock,std::chrono::milliseconds(10),[&] {return !leader_;})) {
                lock.unlock();
                const bool stop=cancelled();
                lock.lock();
                if (stop) {
                    if (leader_) release();
                    return 0;
                }
            }
            if (error_) std::rethrow_exception(error_);
            return copied_;
        }

        // Close this boundary before the helper advances its recurrence.
        // If nobody needs this exact window, leave the prefix on the helper.
        // Copies run outside the registry lock and are published by the tail.
        bool checkpoint(unsigned end) {
            std::lock_guard lock(group_->mutex_);
            frontier_=end;
            return std::ranges::any_of(group_->slots_,[&](auto* w) {
                return w && w->leader_==this && w->match_==end;
            });
        }

        // Serialize publication against a waiter detaching on cancellation.
        // A failed copy must not let a partly updated lane resume generation.
        unsigned publish(size_t end,bool first,bool last,auto&& copy,unsigned panel=0) {
            if (!group_) return 0;
            std::lock_guard lock(group_->mutex_);
            if (leader_!=this) return 0;
            // Once stage 0 has advanced, a late reader can join only at a
            // later boundary. Wake it after all stages copied the same prefix.
            if (first) frontier_=unsigned(end);
            // Readers taking the extension get one state transfer at the
            // later boundary. Everyone else is released at this one.
            const auto extra=panel && first && last ? extend(unsigned(end),panel) : 0;
            try {
                for (auto*& w:group_->slots_) {
                    if (!w || w->leader_!=this || w->match_!=end) continue;
                    copy(lane_,w->lane_,w->begin_,unsigned(end));
                    if (!last) continue;
                    w->copied_=unsigned(end)-w->begin_;
                    w->leader_=nullptr;
                    w=nullptr;
                    group_->changed_.notify_all();
                }
            } catch (...) {
                error_=std::current_exception();
                release();
                throw;
            }
            if (last && end==limit_) release();
            return extra;
        }
    };
};
}
