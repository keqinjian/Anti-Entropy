#pragma once
#include "execution/document_marks.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <exception>
#include <functional>
#include <numeric>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae::qwen::detail {

struct History {
    std::string principal;
    std::vector<int> prompt, live;
    std::vector<float> logits;
    std::vector<int> pages;
    size_t checkpoint=0; // Committed generation cursor, without its own logits.
    size_t document=0;   // Earlier window inside prompt, independent of the reply.
    DocumentMarks marks;
    bool busy=false;
    uint64_t used=0;

    size_t match(std::span<const int> ids,const std::string& owner) const {
        auto starts=[&](std::span<const int> prefix) {
            return prefix.size()<=ids.size() && std::equal(prefix.begin(),prefix.end(),ids.begin());
        };
        if (owner.empty() || owner!=principal) return 0;
        if (!live.empty() && live.size()<ids.size() && starts(live)) return live.size();
        // A chat checkpoint can precede the generation-only suffix. A
        // complete prompt match also has the cached first distribution.
        if (checkpoint && prompt.size()>checkpoint && starts(prompt)) return prompt.size();
        if (checkpoint && checkpoint<ids.size() && starts(std::span(live).first(checkpoint))) return checkpoint;
        if (marks.latest()) {
            const auto diff=std::mismatch(prompt.begin(),prompt.end(),ids.begin(),ids.end());
            const auto common=size_t(diff.first-prompt.begin());
            if (common==prompt.size()) return common;
            unsigned hit=0;
            for (auto at:marks.positions)
                if (at<=common && at<ids.size()) hit=std::max(hit,at);
            return hit;
        }
        if (starts(prompt)) return prompt.size();
        return document && document<ids.size() && starts(std::span(prompt).first(document)) ? document : 0;
    }
    void discard_live() { live.clear(); checkpoint=0; }
    void invalidate() { discard_live(); document=0; marks={}; prompt.clear(); logits.clear(); }
};

// Decide while the lease still owns this slot. A cancelled or throwing
// turn can leave GPU state ahead of the sequence delivered to the caller.
struct HistoryCommit {
    History& state;
    bool keep=false;
    ~HistoryCommit() { if (!keep) state.invalidate(); }
};

// Count the whole request before its first GPU operation. Thus two
// generative streams can never each be waiting for the other's final page.
// Idle prefixes retain physical pages, but do not hold admission credits.
class KvPool {
    std::vector<int> free_;
    struct Waiter { unsigned need, passed=0; };
    std::deque<Waiter*> waiting_;
    unsigned credits_=0;
public:
    static constexpr unsigned page=64;
    bool lending=false; // One mapped decode owns the unassigned suffix.
    static unsigned pages(size_t tokens) { return unsigned((tokens+page-1)/page); }
    explicit KvPool(unsigned tokens):free_(tokens/page),credits_(unsigned(free_.size())) {
        // Recycled low pages go first, preserving the contiguous free tail.
        std::iota(free_.begin(),free_.end(),0);
    }
    size_t queued() const { return waiting_.size(); }
    bool enter(unsigned need,std::unique_lock<std::mutex>& lock,std::condition_variable& changed,
               const std::function<bool()>& cancel) {
        if (lending || need>credits_ || !waiting_.empty()) {
            Waiter self{need};
            waiting_.push_back(&self);
            // Spend otherwise idle pages on at most two small requests
            // before reserving the next release for the older long job.
            auto ready=[&] {
                if (lending) return false;
                for (auto* w:waiting_) {
                    if (w->need<=credits_) return w==&self;
                    if (w->passed>=2) break;
                }
                return false;
            };
            auto remove=[&] {
                std::erase(waiting_,&self);
                changed.notify_all();
            };
            while (!changed.wait_for(lock,std::chrono::milliseconds(10),ready)) {
                lock.unlock();
                bool stop;
                try { stop=cancel && cancel(); }
                catch (...) { lock.lock(); remove(); throw; }
                lock.lock();
                if (stop) { remove(); return false; }
            }
            for (auto* w:waiting_) {
                if (w==&self) break;
                ++w->passed;
            }
            remove();
        }
        credits_-=need;
        return true;
    }
    void trim(History& h,unsigned keep) {
        while (h.pages.size()>keep) {
            free_.push_back(h.pages.back());
            std::push_heap(free_.begin(),free_.end(),std::greater<>{});
            h.pages.pop_back();
        }
    }
    unsigned assign(History& h,std::span<History> lanes,unsigned need) {
        unsigned evicted=0;
        trim(h,need);
        if (h.prompt.size()>need*page) h.invalidate();
        else if (h.live.size()>need*page) h.discard_live();
        while (free_.size()+h.pages.size()<need) {
            History* victim=nullptr;
            for (auto& x:lanes)
                if (!x.busy && !x.pages.empty() && (!victim || x.used<victim->used)) victim=&x;
            victim->invalidate();
            evicted+=unsigned(victim->pages.size());
            trim(*victim,0);
        }
        while (h.pages.size()<need) {
            h.pages.push_back(free_.front());
            std::pop_heap(free_.begin(),free_.end(),std::greater<>{});
            free_.pop_back();
        }
        return evicted;
    }
    void leave(History& h) {
        credits_+=unsigned(h.pages.size());
        trim(h,pages(std::max(h.live.size(),h.prompt.size())));
    }
};

// A cold reader lends time only when the short batch can finish before
// the reader and the predicted delay fits the first-token allowance.
struct PrefillPace {
    double band_ms;
    bool admit(double total,double remaining,double paid,double work,double age,bool full) const {
        // Reserve a band for launching a small batch and one for its writers.
        const double cost=work+2*band_ms;
        return remaining>cost && paid+cost<=std::max(10.,total*.05) &&
               (full || age>=std::min(cost,5*band_ms));
    }

    unsigned layer=0;
    double layer_ms=0;
    // Packed prefill can yield at a layer boundary without splitting a
    // prompt. Price the next group from device work alone. The last handoff
    // consumes part of the writer interval, never more than half of it.
    int next(unsigned pass,unsigned depth,double busy,double wait) {
        const auto cost=busy/(pass-layer);
        layer_ms=layer_ms ? .5*(layer_ms+cost) : cost;
        layer=pass;
        const auto budget=2*band_ms-std::clamp(wait,band_ms/4,band_ms);
        const auto left=int(depth-pass);
        return layer_ms*left<=budget ? left : std::max(1,int(budget/layer_ms+.5));
    }
};

// A lane binds mutable model state to one request. A turn lends it the
// shared execution workspace for one prefill chunk or verification batch.
// No GPU resource is held while the client consumes an emitted piece.
class Lanes {
    std::vector<History> history_;
    KvPool kv_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<unsigned> prefill_,decode_;
    std::array<bool,8> burst_{};
    struct Cursor {
        unsigned layer,quota;
        bool bulk,staged,decode_only;
        uint64_t ticket;
    };
    std::array<Cursor,8> cursor_{};
    uint64_t clock_=0,ticket_=0;
    unsigned active_=0,decoding_=0,streak_=0;
    std::bitset<8> opening_;
    bool executing_=false,trailing_=false;
    static constexpr unsigned reply_turns=8;
    using Clock=std::chrono::steady_clock;
    Clock::time_point handoff_{},last_decode_{};
    struct Band {
        Clock::time_point issued{};
        Clock::duration previous{};
    };

    // Let a second request catch up to a parked layer while its experts
    // are still hot. Promote the oldest waiters after 128 dispatches.
    void prefill(unsigned slot,unsigned layer,bool bulk,bool staged,bool decode_only,Band& band) {
        const auto prev=cursor_[slot];
        // Freeze the grant while queued. A reader becoming a writer must
        // not change which sleeping thread is entitled to the next turn.
        unsigned grant=burst_[slot] || (layer && !bulk) ? 1 : 4;
        if (layer && staged) {
            grant=bulk ? 1u : std::clamp(decoding_,1u,2u);
            if (opening_.any()) grant=reply_turns;
        }
        cursor_[slot]={layer,grant,bulk,staged,decode_only,ticket_++};
        prefill_.push_back(slot);
        auto key=[&](unsigned lane) {
            auto q=cursor_[lane];
            if (ticket_-q.ticket>128) return std::tuple{0u,0u,q.ticket};
            // A decode-only handoff returns to the reader before another
            // prompt can start. Aged waiters keep their priority.
            return std::tuple{q.decode_only ? 1u : 2u+q.bulk,q.layer,q.ticket};
        };
        std::sort(prefill_.begin(),prefill_.end(),[&](auto a,auto b){ return key(a)<key(b); });
        if (!layer) return;
        executing_=false;
        const auto head=cursor_[prefill_.front()];
        const bool paired=head.layer==prev.layer && head.bulk==prev.bulk;
        const auto now=Clock::now();
        auto gap=now-last_decode_;
        auto interval=std::chrono::milliseconds(head.staged ? 45 : 120);
        // For a single waiting writer, choose the fence nearest the target.
        // Estimate the next group from the last two, excluding time parked.
        // Never charge this reader's work against another reader at the head.
        if (head.staged && !head.bulk && prefill_.front()==slot && decoding_==1 &&
            !decode_.empty() && band.issued!=Clock::time_point{}) {
            // Reserve one third of the display interval for verification.
            // A single decode cohort returns immediately to this reader.
            interval=interval*2/3;
            const auto busy=now-band.issued;
            gap+=(band.previous+busy)/4;
            band.previous=busy;
        }
        // With two grants a solo writer and the other writers' batch can
        // both advance at the same fence. Avoid alternating on every layer.
        // A short arrival can follow a long layer group. Grant one queued
        // decode first so two prefill bursts never stall the writer together.
        if (bulk && !head.bulk && !decode_.empty()) streak_=head.quota-1;
        else if ((paired && decode_.empty()) || (!head.bulk && head.quota<reply_turns && gap<interval))
            streak_=head.quota;
        ready_.notify_all();
    }

    unsigned quota() const {
        return prefill_.empty() ? 4 : cursor_[prefill_.front()].quota;
    }
    auto& next() {
        return decode_.empty() || (!prefill_.empty() && streak_>=quota()) ? prefill_:decode_;
    }

public:
    explicit Lanes(unsigned count,unsigned pooled=0):history_(count),kv_(pooled) {}

    class Lease {
        Lanes& owner_;
        bool decoding_=false,pooled_=false;
    public:
        unsigned slot;
        bool decoding_on_arrival,rewind=false,document=false;
        size_t matched=0;
        unsigned evicted=0;
        Lease(Lanes& pool,std::span<const int> ids,const std::string& principal,
              unsigned need=0,const std::function<bool()>& cancel={},unsigned* common=nullptr)
            : owner_(pool),slot(unsigned(pool.history_.size())) {
            std::unique_lock guard(pool.mutex_);
            if (pool.active_+pool.kv_.queued()>=pool.history_.size())
                throw std::runtime_error("no free generation lane");
            if (need && !pool.kv_.enter(need,guard,pool.ready_,cancel)) return;
            for (unsigned i=0;i<pool.history_.size();++i) {
                auto& h=pool.history_[i];
                if (h.busy) continue;
                auto match=h.match(ids,principal);
                if (slot==pool.history_.size() || match>matched ||
                    (match==matched && h.used<pool.history_[slot].used)) {
                    slot=i;
                    matched=match;
                }
            }
            decoding_on_arrival=pool.decoding_!=0;
            history().busy=true;
            // A shorter request keeps every matched page, even when assign
            // discards the rest of the previous live history.
            document=matched && matched==history().document;
            rewind=matched && (document || matched==history().checkpoint);
            if (common) {
                // Inspect only the winning history before its pages are trimmed.
                // A checkpoint proves the live prefix. A prompt hit proves only the prompt.
                const auto& live=history().live;
                size_t length=matched;
                if (matched && matched<std::min(ids.size(),live.size())) {
                    const size_t start=rewind?matched:0;
                    const auto diff=std::mismatch(live.begin()+start,live.end(),ids.begin()+start,ids.end());
                    length=std::max(matched,size_t(diff.first-live.begin()));
                }
                *common=unsigned(length);
            }
            pooled_=need!=0;
            if (pooled_) evicted=pool.kv_.assign(history(),pool.history_,need);
            ++pool.active_;
        }
        Lease(const Lease&)=delete;
        explicit operator bool() const { return slot!=owner_.history_.size(); }
        History& history() const { return owner_.history_[slot]; }
        bool writing() const {
            std::lock_guard guard(owner_.mutex_);
            return owner_.decoding_!=0;
        }
        // A prefill, stalled upload or image-only request is not a peer
        // available for a text decode cohort.
        bool has_decode_peer(unsigned short_progress=0) {
            std::lock_guard guard(owner_.mutex_);
            if (!decoding_) {
                decoding_=true;
                ++owner_.decoding_;
            }
            owner_.opening_.set(slot,short_progress && short_progress<=reply_turns);
            return owner_.decoding_>1;
        }
        ~Lease() {
            if (!*this) return;
            std::lock_guard guard(owner_.mutex_);
            if (pooled_) {
                owner_.kv_.leave(history());
                owner_.ready_.notify_all();
            }
            history().used=++owner_.clock_;
            history().busy=false;
            --owner_.active_;
            if (decoding_) --owner_.decoding_;
            owner_.opening_.reset(slot);
        }
    };

    class Turn {
        Lanes& pool_;
        unsigned slot_;
        bool tail_=false;
        Band band_;
        void acquire(bool decode,unsigned layer=0,bool bulk=false,bool burst=false,bool overlap=false) {
            auto& p=pool_;
            unsigned slot=slot_;
            std::unique_lock lock(p.mutex_);
            auto& q=decode?p.decode_:p.prefill_;
            if (decode) q.push_back(slot);
            else {
                p.burst_[slot]=burst;
                p.prefill(slot,layer,bulk,staged,decode_only,band_);
            }
            auto eligible=[&] {return !p.executing_ && (!p.trailing_ || overlap) && p.next().front()==slot;};
            p.ready_.wait(lock,eligible);
            // A decoder briefly leaves the queue to deliver its token. Let
            // it re-enter before dispatching a much longer prefill tile.
            while (!decode && p.streak_ && p.streak_<p.quota() && std::chrono::steady_clock::now()<p.handoff_) {
                lock.unlock();
                std::this_thread::yield();
                lock.lock();
                p.ready_.wait(lock,eligible);
            }
            q.pop_front();
            p.executing_=true;
            p.streak_=decode?std::min(p.streak_+1,reply_turns):0;
            active=p.active_;
            decoding=p.decoding_;
            if (!decode && !bulk && decoding==1) band_.issued=Clock::now();
            else band_={};
        }
    public:
        unsigned active,decoding;
        bool staged=false,decode_only=false;
        Turn(Lanes& p,unsigned slot,bool decode,bool burst=false,bool overlap=false):pool_(p),slot_(slot) {
            acquire(decode,0,false,burst,overlap);
        }
        Turn(const Turn&)=delete;

        // Credits exclude idle prefixes. Count every physical reservation,
        // including future output, and let queued admissions go first.
        unsigned borrow_tail(unsigned capacity) {
            std::lock_guard guard(pool_.mutex_);
            if (pool_.kv_.queued()) return capacity;
            int last=-1;
            for (const auto& h:pool_.history_)
                for (int page:h.pages) last=std::max(last,page);
            const auto end=unsigned(last+1)*KvPool::page;
            pool_.kv_.lending=end<capacity;
            return end;
        }
        ~Turn() {
            {
                std::lock_guard guard(pool_.mutex_);
                if (tail_) pool_.trailing_=false;
                else {
                    pool_.kv_.lending=false;
                    pool_.executing_=false;
                }
                if (pool_.streak_ && pool_.active_>1) {
                    pool_.last_decode_=std::chrono::steady_clock::now();
                    pool_.handoff_=pool_.last_decode_+std::chrono::microseconds(pool_.opening_.any() ? 900 : 200);
                }
            }
            pool_.ready_.notify_all();
        }

        // A second group can run on the first device only after all of the
        // previous group's rows have crossed the bridge. Other paths wait
        // for both stages, including a prefix restore or a parked prefill.
        void join() {
            std::unique_lock lock(pool_.mutex_);
            pool_.ready_.wait(lock,[&] {return !pool_.trailing_;});
        }
        void transfer() {
            std::unique_lock lock(pool_.mutex_);
            pool_.ready_.wait(lock,[&] {return !pool_.trailing_;});
            tail_=pool_.trailing_=true;
            pool_.executing_=false;
            lock.unlock();
            pool_.ready_.notify_all();
        }

        bool waiting(bool finishing=false) const {
            std::lock_guard guard(pool_.mutex_);
            if (!pool_.decode_.empty()) return true;
            if (decode_only) return false;
            // Finish one prompt first during a cold burst, but never hold up
            // a live decoder or a short prompt to do it.
            if (!finishing || pool_.decoding_) return !pool_.prefill_.empty();
            return std::any_of(pool_.prefill_.begin(),pool_.prefill_.end(),
                               [&](auto i) { return pool_.burst_[i]; });
        }
        void requeue(unsigned layer,bool bulk) { acquire(false,layer,bulk); }
    };
};

// Each caller owns its ticket until the leader publishes completion. The
// leader takes a normal scheduler turn, so prefill and non-batched jobs keep
// their place. Transport and sampling stay on their own request threads.
template<class Row,bool prompt=false>
class Cohorts {
    struct Ticket {
        Row* row;
        bool done=false,cold=false,staged=false;
        std::exception_ptr error;
    };
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<Ticket*,8> pending_{};
    std::atomic<Ticket*> offered_=nullptr;
    std::atomic<unsigned> solo_us_=0;
    unsigned count_=0;
    enum class Leader { idle, running, staged };
    Leader leader_=Leader::idle;
    unsigned window_=0,slice_=0,grace_us_=0,wave_limit_=0;
    bool adapt_=false;

    // Seal this burst before waking its writers. Keep slow devices on the
    // interruptible path if a full window is likely to take a second.
    void stage_waiters(std::span<Ticket* const> group,std::chrono::steady_clock::duration elapsed) requires prompt {
        const auto lead=group.front()->row->input.size();
        if (count_<2 || lead<=slice_) return;
        unsigned packed=0;
        for (auto* t:group) packed+=t->row->count;
        if (elapsed*window_>=std::chrono::seconds(1)*packed) return;
        for (unsigned i=0;i<count_;++i) {
            auto& peer=*pending_[i];
            const auto n=peer.row->input.size();
            peer.staged=peer.cold && n>slice_ && n<=2*lead && 2*n>=lead;
        }
    }

    // Group whole prompts. Leave a pair for the last turn where possible.
    unsigned staged_batch() const requires prompt {
        auto size=[&](unsigned i) { return pending_[i]->row->input.size(); };
        unsigned n=0,left=window_;
        while (n<count_ && pending_[n]->staged && size(n)<=left) {
            left-=unsigned(size(n));
            ++n;
        }
        if (n>2 && n+1==count_ && pending_[n]->staged && size(n-1)+size(n)<=window_) --n;
        return n;
    }

    // Give a short prompt priority over a much longer cold leader. The
    // leader can retry once, then returns to the ordinary FIFO path.
    bool prefer_short(std::unique_lock<std::mutex>& lock,const std::atomic<unsigned>& arrivals) requires prompt {
        using namespace std::chrono;
        const auto start=steady_clock::now();
        const auto lead=pending_[0]->row->input.size();
        const auto budget=microseconds(std::min<size_t>(1000,lead));
        size_t left=window_-lead;
        unsigned next=1;
        for (;;) {
            while (next<count_) {
                const auto n=pending_[next]->row->input.size();
                if (4*n<=lead || (n<=slice_ && 2*n<=lead)) {
                    auto first=pending_.begin()+next;
                    std::rotate(pending_.begin()+1,first,first+1);
                    return true;
                }
                left-=std::min(left,n);
                ++next;
            }
            if (!left || lead<=slice_ || pending_[0]->staged || count_==pending_.size()) return false;
            const auto elapsed=steady_clock::now()-start;
            if (elapsed>=budget || (elapsed>=microseconds(100) &&
                arrivals.load(std::memory_order_relaxed)<=count_)) return false;
            lock.unlock();
            std::this_thread::yield();
            lock.lock();
        }
    }
public:
    explicit Cohorts(bool adapt=false) requires (!prompt) : adapt_(adapt) {}
    Cohorts(unsigned window,unsigned slice,unsigned wave_limit=0) requires prompt
        : window_(window),slice_(std::min(slice,window)),wave_limit_(std::min(window,wave_limit)) {}

    // Only the head of the queue can form the next packed short batch.
    auto short_batch() requires prompt {
        std::lock_guard guard(mutex_);
        unsigned rows=0;
        for (unsigned i=0;i<count_;++i) {
            const auto n=pending_[i]->row->input.size();
            if (n>slice_ || n>window_-rows) break;
            rows+=unsigned(n);
        }
        return std::pair{rows,rows ? pending_[0]->row->queued : std::chrono::steady_clock::time_point{}};
    }

    // The lone writer keeps its normal graph unless a reader is waiting.
    // Only the elected leader dereferences the ticket, under mutex_.
    bool has_reader() const { return offered_.load(std::memory_order_relaxed)!=nullptr; }
    void note_solo(std::chrono::steady_clock::duration elapsed) {
        const auto us=std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        solo_us_.store(unsigned(std::min<int64_t>(8000,us+us/4+200)),std::memory_order_relaxed);
    }
    // Offer only during a measured step. A stalled writer cannot reserve
    // the device or prevent fallback to an ordinary prefill turn.
    bool offer(Row& row) requires (!prompt) {
        using namespace std::chrono;
        std::unique_lock lock(mutex_);
        const auto budget=leader_==Leader::idle && !count_ ? solo_us_.load(std::memory_order_relaxed) : 30*grace_us_;
        if (has_reader() || !budget) return false;
        Ticket ticket{&row};
        offered_.store(&ticket,std::memory_order_relaxed);
        auto claimed=[&]{return offered_.load(std::memory_order_relaxed)!=&ticket;};
        if (!changed_.wait_for(lock,microseconds(budget),claimed)) {
            offered_.store(nullptr,std::memory_order_relaxed);
            return false;
        }
        changed_.wait(lock,[&]{ return ticket.done; });
        if (ticket.error) std::rethrow_exception(ticket.error);
        return true;
    }

    template<unsigned first_width=0,class Execute,class Wave=std::nullptr_t>
    bool submit(Lanes& lanes,Row& row,Execute execute,bool burst=false,bool can_park=false,
                Wave wave=nullptr,const std::atomic<unsigned>* arrivals=nullptr,bool streamed=false,
                bool park_short=false) {
        constexpr bool duplex=first_width!=0;
        constexpr bool mixed=!prompt && !duplex &&
            std::is_invocable_v<Execute,std::span<Row*>,Lanes::Turn&,Row*>;
        static_assert(!duplex || !prompt);
        Ticket ticket{&row};
        if constexpr (prompt) {
            const bool pack=arrivals && can_park && !wave_limit_;
            ticket.cold=pack && burst;
            ticket.staged=pack && !burst && row.input.size()>slice_;
        }
        std::unique_lock lock(mutex_);
        if constexpr (prompt && !std::is_same_v<Wave,std::nullptr_t>) {
            // The staged batch is already out of pending_. Its successor
            // can have a very different length and need not be staged.
            if (leader_==Leader::staged && row.input.size()<=slice_) {
                lock.unlock();
                Lanes::Turn turn(lanes,row.slot,false,burst);
                row.count=unsigned(row.input.size());
                execute(std::span(&ticket.row,1));
                return true;
            }
        }
        pending_[count_++]=&ticket;
        if constexpr (prompt) if (streamed && count_==2) changed_.notify_all();
        changed_.wait(lock,[&] { return ticket.done || (leader_==Leader::idle && pending_[0]==&ticket); });
        if (!ticket.done) {
            leader_=ticket.staged?Leader::staged:Leader::running;
            lock.unlock();
            {
                // The first writer can queue a solo decode before its peers
                // form a batch. Give both the ordinary decode quota between
                // staged windows. Only the initial burst gets a fast turn.
                Lanes::Turn turn(lanes,row.slot,!prompt,burst && !ticket.staged,duplex);
                lock.lock();
                // A cold burst may now have a live writer. Use otherwise idle
                // stages for complete prompts of comparable cost. Preserve a
                // short arrival's place and cap the wait for the first answer.
                unsigned independent=0,contiguous=0;
                if constexpr (prompt && !std::is_same_v<Wave,std::nullptr_t>) {
                    if (burst && can_park && turn.decoding && row.input.size()>slice_) {
                        while (independent<std::min(count_,4u)) {
                            const auto n=pending_[independent]->row->input.size();
                            if (n<=slice_ || n>wave_limit_ || n>2*row.input.size() || 2*n<row.input.size()) break;
                            ++independent;
                        }
                        if (independent<2) independent=0;
                    }
                }
                const bool cold=ticket.cold && !turn.decoding;
                // A staged batch still takes a fresh turn between windows.
                // A lone long prompt must use the interruptible path if a
                // writer has started. Keep its original tile boundaries.
                if constexpr (prompt) {
                    if (ticket.staged) contiguous=staged_batch();
                    turn.staged=contiguous!=0;
                    // A solo streamed prompt must yield by layer. Otherwise a
                    // near miss blocks its peer for a second full weight scan.
                    if (streamed && !turn.decoding && count_==1 && row.input.size()<window_ &&
                        arrivals->load(std::memory_order_relaxed)>1)
                        changed_.wait_for(lock,std::chrono::milliseconds(2),[&] { return count_>1; });
                    const bool solo=streamed && (turn.decoding || count_<2 ||
                        pending_[1]->row->input.size()>window_-row.input.size());
                    if (solo || ((cold || contiguous) && prefer_short(lock,*arrivals)) ||
                        (can_park && turn.decoding && row.input.size()>slice_ && !independent && !contiguous)) {
                        std::move(pending_.begin()+1,pending_.begin()+count_,pending_.begin());
                        --count_;
                        leader_=Leader::idle;
                        lock.unlock();
                        changed_.notify_all();
                        return false;
                    }
                }
                // Give recently released peers a chance to sample and rejoin.
                // A coarse OS timer here costs more than one decode step.
                const bool stripe=duplex && turn.decoding>=first_width;
                auto target=prompt?turn.active-turn.decoding:turn.decoding;
                if (stripe) target=(target+1)/2;
                if (!cold && !contiguous && (count_<target || (prompt && burst && !turn.decoding && count_==1))) {
                    using namespace std::chrono;
                    const auto end=steady_clock::now()+microseconds(prompt?100u:std::max(grace_us_,turn.decoding>4?380u:120u));
                    do {
                        lock.unlock();
                        std::this_thread::yield();
                        lock.lock();
                    } while (count_<(prompt?8u:target) && steady_clock::now()<end);
                }
                const auto group=pending_;
                auto n=count_;
                if constexpr (prompt) {
                    // Keep each prompt's tile boundaries stable. A short tail
                    // may share a window but must never cut another tile.
                    // A cold arrival may have waited behind a now-live writer.
                    n=independent+contiguous;
                    unsigned left=n ? 0 : turn.decoding ? slice_ : window_;
                    for (unsigned i=0;i<n;++i) group[i]->row->count=unsigned(group[i]->row->input.size());
                    while (n<count_ && left) {
                        auto& r=*pending_[n]->row;
                        if (n && (r.input.size()>left || (cold && r.input.size()>2*row.input.size()))) break;
                        ++n;
                        r.count=std::min(left,unsigned(r.input.size()));
                        left-=r.count;
                    }
                }
                if (stripe) n=std::min(n,target);
                if (n<count_) std::move(pending_.begin()+n,pending_.begin()+count_,pending_.begin());
                count_-=n;
                // Another leader may queue behind our front half. Turn
                // keeps that leader out of this group's device and bridge.
                // Keep the parked window as leader. Over its GPU time,
                // staggered readers assemble the next group without any
                // timer. Short arrivals bypass this queue at the next fence.
                const bool handoff=duplex || independent;
                if (handoff) {
                    leader_=Leader::idle;
                    changed_.notify_all();
                }
                Ticket* reader=nullptr;
                if constexpr (mixed) {
                    reader=offered_.load(std::memory_order_relaxed);
                    if (reader) offered_.store(nullptr,std::memory_order_relaxed);
                }
                lock.unlock();
                std::array<Row*,8> rows;
                for (unsigned i=0;i<n;++i) rows[i]=group[i]->row;
                std::exception_ptr error;
                using namespace std::chrono;
                const auto begin=adapt_ || cold ? steady_clock::now() : steady_clock::time_point{};
                try {
                    auto batch=std::span(rows).first(n);
                    if constexpr (duplex) execute(batch,turn,stripe && n>1);
                    else if constexpr (mixed) execute(batch,turn,reader?reader->row:nullptr);
                    else if constexpr (prompt && !std::is_same_v<Wave,std::nullptr_t>) {
                        // A burst can form while the first reader still owns
                        // the device. Keep its packed shape when that reader
                        // becomes a writer, and give the writer layer turns.
                        const bool interrupt=park_short && n>1 && turn.active>n;
                        if (independent || contiguous || interrupt) wave(batch,turn);
                        else execute(batch);
                    } else if constexpr (std::is_invocable_v<Execute,decltype(batch),Lanes::Turn&>) execute(batch,turn);
                    else execute(batch);
                }
                catch (...) { error=std::current_exception(); }
                lock.lock();
                if constexpr (prompt) {
                    if (cold && !ticket.staged && !error)
                        stage_waiters(std::span(group).first(n),steady_clock::now()-begin);
                }
                if (reader) {
                    reader->error=error;
                    reader->done=true;
                } else if (adapt_) {
                    // A late peer waiting at completion narrowly missed the
                    // batch. Spend up to 4% of a step to catch it next time.
                    // Never keep paying for a blocked client.
                    auto us=duration_cast<microseconds>(steady_clock::now()-begin).count();
                    grace_us_=count_ || n==target ? unsigned(std::min<int64_t>(1000,us/25)) : grace_us_/2;
                }
                for (unsigned i=0;i<n;++i) {
                    group[i]->error=error;
                    group[i]->done=true;
                }
                if (!handoff) leader_=Leader::idle;
            }
            lock.unlock();
            changed_.notify_all();
        }
        if (ticket.error) std::rethrow_exception(ticket.error);
        return true;
    }
};
}
