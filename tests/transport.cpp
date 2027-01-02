#include "core/double_buffer.hpp"
#include "execution/lanes.hpp"
#include "execution/prefix_flights.hpp"
#include <future>
#include <stdexcept>

using ae::transport::double_buffer;

// Drive the other arrivals from the wait callback, outside the registry
// lock. No thread timing or GPU resources are needed for this ordering.
static void helper_leases() {
    using Flights=ae::qwen::detail::PrefixFlights;
    Flights registry;
    std::mutex helper;
    const std::array ids{1,2,3,4,5};
    auto unexpected=[]()->bool { throw std::runtime_error("unexpected prefix wait"); };
    std::optional<Flights::Window> first(std::in_place);
    first->join(registry,{0,{}},"a",ids,0,2,2,unexpected);
    std::unique_lock loan(helper,std::defer_lock);
    Flights::Window waiting;
    const auto copied=waiting.join(registry,{1,{}},"a",ids,0,2,2,[&] {
        if (loan) throw std::runtime_error("reader held the helper while waiting");
        std::unique_lock other(helper,std::defer_lock);
        Flights::Window independent,late;
        if (independent.join(registry,{2,{}},"b",ids,0,2,2,unexpected,&other) || !other)
            throw std::runtime_error("independent producer lost the helper");
        const auto inherited=late.join(registry,{3,{}},"b",ids,0,2,2,[&] {
            if (!independent.checkpoint(4)) throw std::runtime_error("missing helper checkpoint");
            independent.publish(4,false,true,[](auto...){});
            return false;
        });
        if (inherited!=4u) throw std::runtime_error("helper did not advertise both full windows");
        first.reset();
        return false;
    },&loan);
    if (copied!=0u || loan) throw std::runtime_error("unpublished prefix became visible");

    Flights::Window retry,cancelled;
    if (retry.join(registry,{1,{}},"a",ids,0,2,2,unexpected,&loan) || !loan)
        throw std::runtime_error("reader could not take over an abandoned prefix");
    if (cancelled.join(registry,{0,{}},"a",ids,0,2,2,[]{return true;})!=0u || retry.checkpoint(4))
        throw std::runtime_error("cancelled reader still subscribed");
}

static void shared_panels() {
    using Flights=ae::qwen::detail::PrefixFlights;
    Flights registry;
    std::array<int,17> ids{};
    auto unexpected=[](auto...)->bool { throw std::runtime_error("unexpected panel transfer"); };
    // Simulate two readers arriving during an eight-row window. Their first
    // differences in the next window determine the two-row panel boundary.
    auto branch=[&](unsigned i,unsigned j,unsigned left_end,unsigned right_end) {
        auto left=ids,right=ids;
        left[i]=right[j]=1;
        Flights::Window owner,a,b;
        owner.join(registry,{0,{}},"a",ids,0,8,8,unexpected);
        std::array<unsigned,3> ends{};
        auto copy=[&](auto src,auto dst,unsigned begin,unsigned end) {
            if (src.slot || !dst.slot || begin || ends.at(dst.slot))
                throw std::runtime_error("wrong or duplicate panel copy");
            ends[dst.slot]=end;
        };
        const auto x=a.join(registry,{1,{}},"a",left,0,8,8,[&] {
            const auto y=b.join(registry,{2,{}},"a",right,0,8,8,[&] {
                const auto more=owner.publish(8,true,true,copy,2);
                if (more+8!=std::max(left_end,right_end)) throw std::runtime_error("wrong panel width");
                if (more) owner.publish(8+more,true,true,copy);
                return false;
            });
            if (y!=right_end || ends[2]!=right_end) throw std::runtime_error("wrong second fork");
            return false;
        });
        if (x!=left_end || ends[1]!=left_end) throw std::runtime_error("wrong first fork");
    };
    branch(15,10,14,8); // One deep fork saves six rows, two shallow forks only four.
    branch(15,12,12,12);
    branch(15,15,8,8);  // The two readers can continue together for a full window.
    branch(15,16,8,8);  // The producer and second reader can do the same.

    {
        Flights::Window owner,late,peer;
        owner.join(registry,{0,{}},"a",ids,8,8,8,unexpected);
        if (late.join(registry,{1,{}},"a",ids,0,8,8,unexpected,nullptr,true))
            throw std::runtime_error("live writer allowed a long catch-up copy");
        const auto copied=peer.join(registry,{2,{}},"a",ids,8,8,8,[&] {
            owner.publish(16,true,true,[](auto,auto,unsigned begin,unsigned end) {
                if (begin!=8 || end!=16) throw std::runtime_error("wrong live copy extent");
            });
            return false;
        },nullptr,true);
        if (copied!=8u) throw std::runtime_error("aligned live readers failed to share");
    }

    for (bool stop_reader:{false,true}) {
        auto other=ids;
        other[15]=1;
        std::optional<Flights::Window> owner(std::in_place);
        owner->join(registry,{0,{}},"a",ids,0,8,8,unexpected);
        Flights::Window reader;
        const auto copied=reader.join(registry,{1,{}},"a",other,0,8,8,[&] {
            if (owner->publish(8,true,true,unexpected,2)!=6) throw std::runtime_error("missed fork");
            if (!stop_reader) owner.reset();
            return stop_reader;
        });
        if (copied!=0u) throw std::runtime_error("published an unfinished panel");
        if (owner) owner->publish(14,true,true,unexpected);
    }
}

static void rolling_prefix() {
    using namespace ae::qwen::detail;
    Lanes lanes(2,4*KvPool::page);
    std::array<int,150> ids;
    std::iota(ids.begin(),ids.end(),0);
    auto first=[&](size_t n){return std::span(ids).first(n);};
    Lanes::Lease peer(lanes,first(1),"b",1);
    {
        Lanes::Lease request(lanes,first(20),"a",3);
        auto& h=request.history();
        h.principal="a";
        h.prompt.assign(ids.begin(),ids.begin()+20);
        h.live.assign(ids.begin(),ids.begin()+149);
        h.checkpoint=90;
        if (h.match(ids,"a")!=149 || h.match(ids,"b") || h.match(first(20),"a")!=20 ||
            h.match(first(90),"a")!=20) throw std::runtime_error("wrong prefix priority or owner");
        ids[103]=-1;
        if (h.match(ids,"a")!=90) throw std::runtime_error("lost committed checkpoint");
        ids[89]=-1;
        if (h.match(ids,"a")!=20) throw std::runtime_error("reused divergent token IDs");
        ids[89]=89;
    }
    auto probe=[&](std::span<const int> input,const char* owner,unsigned hit,unsigned expected) {
        unsigned common=0;
        Lanes::Lease read(lanes,input,owner,3,{},&common);
        if (read.matched!=hit || common!=expected) throw std::runtime_error("wrong selected history length");
    };
    probe(ids,"b",0,0);
    probe(first(20),"a",20,20);
    probe(first(90),"a",20,90);
    probe(first(149),"a",90,103);
    ids[103]=103;
    probe(ids,"a",149,149);
    ids[103]=-1;
    unsigned common=0;
    Lanes::Lease branch(lanes,first(105),"a",2,{},&common);
    auto& h=branch.history();
    if (branch.matched!=90 || common!=103 || !branch.rewind || h.pages.size()!=2 || h.pages.front()!=1)
        throw std::runtime_error("trimming lost retained checkpoint pages");
    if (h.match(ids,"a")!=20) throw std::runtime_error("trimmed state still advertised");
    h.invalidate();
    if (h.match(ids,"a")) throw std::runtime_error("cancelled prefix still advertised");
}

static void document_edits() {
    using namespace ae::qwen::detail;
    for (auto size:{32768u,210000u}) for (auto tile:{1024u,2048u,4096u}) {
        History h;
        h.principal="owner";
        h.prompt.resize(size);
        h.live=h.prompt;
        h.marks=DocumentMarks::targets(0,size,tile,DocumentMarks::capacity);
        auto ids=h.prompt;
        ids[size-9216]=1;
        const auto match=h.match(ids,"owner");
        if (match>size-9216 || match<size-16384 || match%tile || h.match(ids,"guest") ||
            h.match(h.prompt,"owner")!=size || h.match(std::span(ids).first(match),"owner")>=match)
            throw std::runtime_error("wrong document rewind, logits boundary or principal");
        h.marks.retain(match);
        if (h.marks.latest()!=match) throw std::runtime_error("stale snapshot after edit");
        { HistoryCommit cancelled{h}; }
        if (h.marks.latest() || h.match(ids,"owner")) throw std::runtime_error("cancelled document reused");
    }
    if (DocumentMarks::targets(0,32768,1024,0).latest() ||
        DocumentMarks::targets(32000,32768,1024,4).latest())
        throw std::runtime_error("document mark without room or committed tile");

    // Grow through short live and exact-prompt appends, then edit across
    // several turns. A single moving tail would strand the earlier marks.
    auto append=[](unsigned size,unsigned step,unsigned turns,unsigned live,unsigned budget) {
        History h;
        h.principal="owner";
        h.marks=DocumentMarks::targets(0,size,4096,4);
        unsigned writes=0;
        for (unsigned turn=0;turn<turns;++turn) {
            const auto cuts=h.marks.updates(size+live,size+step,4096,4,size);
            for (unsigned i=0;i<4;++i) if (auto at=cuts.positions[i]) {
                if (at<size+live || at>size+step || (live && at==size+live))
                    throw std::runtime_error("snapshot with uncommitted draft pairs");
                h.marks.positions[i]=at;
                ++writes;
            }
            size+=step;
        }
        h.prompt.resize(size);
        auto ids=h.prompt;
        ids[size-9216]=1;
        auto hit=h.match(ids,"owner");
        if (!writes || writes>budget || hit>size-9216 || size-hit>24576)
            throw std::runtime_error("ineffective document marks after appends");
    };
    append(4096,4096,40,0,20);
    append(32768,8192,20,0,20);
    append(32768,256,100,64,4);
}

static void prefill_pacing() {
    using namespace ae::qwen::detail;
    PrefillPace pace{22.5};
    // Occupancy cannot override the long reader's allowance. Count all
    // previous handoffs and leave the final few layers uninterrupted.
    if (pace.admit(570,400,0,35,100,true) || !pace.admit(3000,2400,0,75,120,false) ||
        pace.admit(3000,2400,50,75,120,true) || pace.admit(3000,90,0,75,120,true) ||
        pace.admit(3000,2400,0,75,10,false))
        throw std::runtime_error("wrong cold handoff budget");
    const int first=pace.next(4,40,32,6);
    const int busy=pace.next(9,40,40,120);
    if (busy>=first || busy<1 || pace.next(39,40,240,0)!=1)
        throw std::runtime_error("lost a packed layer boundary");

    // Hold the first reader's turn until both short callers have queued.
    // Neither their arrival order nor host wake-up timing affects the group.
    using namespace std::chrono;
    Lanes lanes(3);
    std::array<int,64> ids{};
    Lanes::Lease main(lanes,ids,"m"), a(lanes,ids,"a"), b(lanes,ids,"b");
    struct Row {
        unsigned slot;
        std::span<const int> input;
        unsigned count=0;
        steady_clock::time_point queued=steady_clock::now();
    };
    Cohorts<Row,true> batch(256,64);
    const std::atomic<unsigned> arrivals{3};
    auto read=[&](unsigned slot) {
        Row row{slot,ids};
        auto unexpected=[](auto) { throw std::runtime_error("short burst blocked the writer"); };
        auto parked=[](auto group,Lanes::Turn& turn) {
            if (group.size()!=2 || group[0]->count!=64 || group[1]->count!=64)
                throw std::runtime_error("short prompt boundaries changed");
            turn.requeue(2,true);
        };
        return batch.submit(lanes,row,unexpected,true,true,parked,&arrivals,false,true);
    };
    std::future<bool> left,right;
    {
        Lanes::Turn reader(lanes,main.slot,false);
        left=std::async(std::launch::async,read,a.slot);
        right=std::async(std::launch::async,read,b.slot);
        const auto end=steady_clock::now()+seconds(2);
        while (batch.short_batch().first<128 && steady_clock::now()<end)
            std::this_thread::sleep_for(milliseconds(1));
    }
    if (!left.get() || !right.get()) throw std::runtime_error("short burst retried");
}

int main() {
    // An intermediate worker may fill the next slot while the tail is
    // reading. At a requested checkpoint no worker may have run ahead.
    int link[3][2]{}, frontier[3]{};
    auto produce=[&](unsigned stage,int i) {
        if (stage && link[stage-1][i&1]!=i) throw std::runtime_error("overwritten tile");
        link[stage][i&1]=frontier[stage]=i;
        return stage==0 && i%7==3;
    };
    auto finish=[&](int i,bool cut) {
        if (link[2][i&1]!=i || cut!=(i%7==3)) throw std::runtime_error("misplaced fence");
        if (cut) for (int last:frontier) if (last!=i) throw std::runtime_error("advanced past fence");
        return true;
    };
    if (!ae::transport::tile_chain(3,31,produce,finish)) return 5;
    if (ae::transport::tile_chain(3,31,produce,[](int i,bool){ return i<3; })) return 6;
    helper_leases();
    shared_panels();
    rolling_prefix();
    document_edits();
    prefill_pacing();
    int slots[2]={-1,-1},next=0;
    auto send=[&](int i,int slot){ slots[slot]=i; };
    auto receive=[&](int i,int slot) {
        if (slots[slot]!=i || next++!=i) throw std::runtime_error("ring order");
        return true;
    };
    if (!double_buffer(33,send,receive) || next!=33) return 1;
    if (double_buffer(33,send,[](int i,int){return i<3;})) return 2;

    // Both callers can be waiting when the other side throws.
    struct Fault {};
    auto fail=[](int i,int) {if (i==2) throw Fault{}; return true;};
    try {
        double_buffer(33,fail,[](int,int){return true;});
        return 3;
    } catch (Fault&) {}
    try {
        double_buffer(33,send,fail);
        return 4;
    } catch (Fault&) {}
}
