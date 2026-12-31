// CPU-only replay of Flash Next expert traffic on a fixed route tape.
// cl /std:c++20 /EHsc /O2 /Isrc /Foout\ /Feout\kv_residency.exe tools\kv_residency.cpp
// out\kv_residency out/m5r-flash/picks0.bin out/m5r-flash/picks1.bin > out/replay.csv
#include "flash/slots.hpp"

#include <fstream>
#include <iostream>

namespace {
using namespace ae::flash;
using namespace ae::flash::detail;
using Bytes=std::uint64_t;
constexpr Bytes MiB=1ull<<20, GiB=1024*MiB;
constexpr unsigned window=2048;

struct Layer {
    unsigned bytes=0;
    std::vector<std::vector<Pick>> tiles;
};
using Tape=std::array<Layer,layers>;

// M5r records one little-endian header, then ten (id, weight) pairs per row.
void read(Tape& tape,const char* path) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error(path);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    while (in.peek()!=EOF) {
        unsigned h[3];
        in.read(reinterpret_cast<char*>(h),sizeof(h));
        auto& layer=tape.at(h[0]);
        if (!h[1] || h[1]>window || !h[2] || (layer.bytes && layer.bytes!=h[2]))
            throw std::runtime_error("invalid Flash route header");
        layer.bytes=h[2];
        auto& picks=layer.tiles.emplace_back(h[1]*active);
        in.read(reinterpret_cast<char*>(picks.data()),picks.size()*sizeof(Pick));
        for (auto p:picks) if (p.expert>=experts) throw std::runtime_error("invalid expert id");
    }
}

// Two fixed 26/22 stages from M5t tracecli.stats, 16K context, SGEMM,
// no graph, draft, panel cache or host compute. Preserve all non-KV charges.
struct Stage {
    unsigned begin,end,slots;
    Bytes allocated;
};
constexpr Stage stages[]={{0,26,275,17145164544},{26,48,110,8545401088}};

// Same transient phases as flash/device.cpp Scratch. Index pools stay FP32.
constexpr Bytes scratch(unsigned n,unsigned context) {
    auto align=[](Bytes bytes){return (bytes+255)&~Bytes(255);};
    auto rows=[&](unsigned cols){return align(4ull*n*cols);};
    const auto common=2*rows(4*width)+rows(width)+rows(4)+align(4ull*std::max(248320u,n*active*hidden));
    const auto qsa=align(std::min(512u,n)*context)+rows(512);
    const auto gdn=4ull*std::min(512u,n)*10752;
    const auto mixer=rows(16384)+rows(96)+std::max<Bytes>(qsa,gdn);
    const auto routed=rows(width)+rows(active*width)+rows(1)+align(80*group_limit(n*active,8));
    return common+std::max(mixer,routed);
}

struct Stats {
    Bytes first=0,repeat=0,decode=0,full=0;
    unsigned permanent=0,initial=0,final=0,capacity=0;
};

Stats replay(const Tape& tape,Stage s,unsigned context,unsigned divisor,unsigned gib,
             unsigned offset,bool borrow) {
    const auto planes=2*(s.end/4-s.begin/4);
    TailSpace tail(planes,context,2048/divisor,s.end-s.begin,[&](unsigned l){return tape[s.begin+l].bytes;});
    const auto old_kv=planes*16384ull*(2048+64); // 128 FP32 index values per four K/V pairs
    const auto new_kv=planes*Bytes(context)*(tail.row_bytes+64);
    const auto base=s.allocated-s.slots*tail.stripe-old_kv+new_kv;
    const auto fixed=unsigned(std::min<Bytes>(experts,(gib*GiB-base)/tail.stripe));
    const auto slab=(32*MiB-80*group_limit(window*active,8))/2;
    Stats stats;
    stats.full=base+experts*tail.stripe;
    stats.permanent=fixed;
    Worklist work(window*active);
    for (unsigned l=s.begin;l<s.end;++l) {
        const auto& layer=tape[l];
        ExpertSlots bank(fixed,ae::CodecPolicy::baseline);
        const auto stripe=unsigned(slab/layer.bytes);
        unsigned end=offset,pages=0;
        for (const auto& picks:layer.tiles) {
            const auto n=unsigned(picks.size()/active);
            end+=n;
            const auto next=borrow ? unsigned(std::min<Bytes>(experts-fixed,tail.available(end))) : 0;
            const auto loan=unsigned((scratch(window,context)-scratch(n,context))/tail.stripe);
            // Cache::resize drops scratch assignments if the KV tail moves.
            if (pages!=next) bank.resize(fixed+std::min(pages,next));
            pages=next;
            stats.capacity=std::min(experts,fixed+pages+loan);
            bank.resize(stats.capacity);
            if (end==offset+n) stats.initial=pages;
            stats.final=pages;
            auto& bytes=end==offset+n ? stats.first : n==1 ? stats.decode : stats.repeat;
            auto submit=[&](auto,auto misses,bool){bytes+=misses.size()*layer.bytes;};
            bank.schedule(work,picks,stripe,submit);
            // The eager SGEMM path tops up a near-complete persistent bank.
            if (n>=1024 && fixed+pages==experts) {
                std::array<Pick,experts> missing;
                unsigned count=0;
                for (unsigned i=0;i<experts;++i)
                    if (bank.lookup(i)<0) missing[count++]={i,1};
                if (count && count<=experts/32)
                    bank.schedule(work,std::span(missing).first(count),stripe,submit);
            }
        }
    }
    return stats;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<2) throw std::runtime_error("usage: kv_residency picks0.bin [picks1.bin ...]");
    Tape tape;
    for (int i=1;i<argc;++i) read(tape,argv[i]);
    unsigned rows=0,decode=0;
    for (const auto& picks:tape[0].tiles) {
        rows+=unsigned(picks.size()/active);
        decode+=picks.size()==active;
    }
    if (!rows || rows>131072) throw std::runtime_error("expected 1 to 131072 rows");
    for (const auto& layer:tape) {
        if (layer.tiles.size()!=tape[0].tiles.size()) throw std::runtime_error("missing layer");
        for (unsigned i=0;i<layer.tiles.size();++i)
            if (layer.tiles[i].size()!=tape[0].tiles[i].size()) throw std::runtime_error("tile mismatch");
    }
    // These stripe sizes anchor the calibrated stage charges to this exact layout.
    for (auto s:stages) {
        Bytes stripe=0;
        for (unsigned l=s.begin;l<s.end;++l) stripe+=tape[l].bytes;
        if (stripe!=(s.begin ? 47488000 : 50739200)) throw std::runtime_error("different Flash layout");
    }
    std::cout<<"context,gib_each,kv_divisor,scenario,stage,offset,rows,decode_steps,full_bytes,"
                 "permanent,first_tail,last_tail,last_capacity,first_bytes,repeat_bytes,decode_bytes\n";
    for (unsigned context:{32768,65536,131072}) if (context>=rows)
    for (unsigned gib:{24,27,28,30})
    for (unsigned divisor:{1,2,8})
    for (std::string_view scenario:{"actual","no_tail","near_limit"})
    for (unsigned i:{0,1}) {
        // Near-limit is a capacity stress test, not an observed long prompt.
        const auto offset=scenario=="near_limit" ? context-rows : 0;
        const auto r=replay(tape,stages[i],context,divisor,gib,offset,scenario!="no_tail");
        std::cout<<context<<','<<gib<<','<<divisor<<','<<scenario<<','<<i<<','<<offset<<','
                 <<rows<<','<<decode<<','<<r.full<<','<<r.permanent<<','<<r.initial<<','<<r.final<<','
                 <<r.capacity<<','<<r.first<<','<<r.repeat<<','<<r.decode<<'\n';
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
