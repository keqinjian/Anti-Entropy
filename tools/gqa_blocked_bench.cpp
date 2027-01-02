// Offline comparison of the original shared-head and explicit blocked host
// GQA paths. The input/geometry are synthetic; no inference or GPU.
#include "backends/cpu_attention_blocked.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
using namespace ae;
using namespace ae::cpu;
using F=std::vector<float>;
using Clock=std::chrono::steady_clock;
constexpr std::size_t MiB=1<<20,displacement=128*MiB;
volatile std::uint64_t sink=0;

struct Options {
    unsigned cores=0,samples=5,repeats=1,seed=270103,tile=0,qheads=0;
    std::uint64_t ram=0;
};
unsigned number(std::string_view text,unsigned max) {
    unsigned n=0;
    const auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),n);
    if (ec!=std::errc{} || end!=text.data()+text.size() || !n || n>max)
        throw std::invalid_argument("invalid blocked GQA benchmark option");
    return n;
}
Options parse(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;i+=2) {
        if (i+1==argc) throw std::invalid_argument("missing option value");
        const std::string_view key=argv[i],value=argv[i+1];
        if (key=="--cores") o.cores=number(value,256);
        else if (key=="--samples") o.samples=number(value,31);
        else if (key=="--repeats") o.repeats=number(value,7);
        else if (key=="--seed") o.seed=number(value,1000000000);
        else if (key=="--ram-mib") o.ram=std::uint64_t(number(value,1048576))*MiB;
        else if (key=="--tile") {
            o.tile=number(value,8);
            if (o.tile!=4 && o.tile!=8) throw std::invalid_argument("tile must be 4 or 8");
        } else if (key=="--qheads") {
            o.qheads=number(value,24);
            if (o.qheads!=16 && o.qheads!=24) throw std::invalid_argument("qheads must be 16 or 24");
        } else throw std::invalid_argument("unknown option");
    }
    if (!o.cores || !o.ram || o.samples<3) throw std::invalid_argument("--cores and --ram-mib required; samples >=3");
    return o;
}
unsigned visible_cpus() {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0,sizeof(mask),&mask)!=0) throw std::runtime_error("cannot verify CPU affinity");
    return CPU_COUNT(&mask);
#else
    return std::thread::hardware_concurrency();
#endif
}
void budget(std::uint64_t bytes,const Options& o) {
    if (bytes>o.ram) throw std::runtime_error("blocked GQA fixture exceeds explicit RAM budget");
}
struct ReadProxy {
    Workers& workers;
    std::vector<std::uint64_t> bank=std::vector<std::uint64_t>(displacement/sizeof(std::uint64_t));
    std::vector<std::uint64_t> sums;
    explicit ReadProxy(Workers& w):workers(w),sums(w.size()) {
        std::mt19937_64 rng(38017);
        for (auto& v:bank) v=rng();
    }
    void run() {
        workers.run([&](unsigned lane) {
            const auto lo=bank.size()*lane/workers.size(),hi=bank.size()*(lane+1)/workers.size();
            sums[lane]=std::accumulate(bank.begin()+lo,bank.begin()+hi,std::uint64_t{0});
        });
        sink=std::accumulate(sums.begin(),sums.end(),std::uint64_t{0});
    }
};

struct Case {std::size_t context,rows;int overlap;bool paged;};
constexpr Case cases[]{
    {128,1,-1,false},{65,3,-1,true},{2051,4,-1,true},{16385,2,-1,false},
    {65539,2,512,true},{65539,2,256,true},{65539,2,0,true},{262143,2,512,true}
};
struct Fixture {
    GqaShape shape;
    std::vector<std::vector<int>> groups;
    std::vector<GqaRow> rows;
    std::vector<int> pages;
    std::size_t visible=0,capacity=0,visible_total=0,union_total=0,runs_total=0;
    F k,v,q,ref,out;
    GqaBlockLayout blocked{};
    std::size_t original_floats=0;
    Fixture(GqaShape s,Case c,GqaHostMode mode,const Options& o):shape(s),groups(c.rows) {
        const auto base=(c.context-c.rows+1)/4;
        for (std::size_t r=0;r<c.rows;++r) {
            const auto pos=c.context-c.rows+r;
            if (c.overlap>=0) {
                const auto common=std::size_t(c.overlap),unique=512-common;
                const auto total=common+unique*c.rows;
                for (std::size_t i=0;i<common;++i) groups[r].push_back(int(i*base/total));
                for (std::size_t i=0;i<unique;++i)
                    groups[r].push_back(int((common+unique*r+i)*base/total));
            }
            rows.push_back({pos,groups[r]});
            const auto length=gqa_visible_tokens(rows.back());
            visible=std::max(visible,length);
            visible_total+=length;
        }
        capacity=c.context;
        if (c.paged) {
            pages.assign((c.context+63)/64,-1);
            int next=0;
            for (auto row:rows) detail::gqa_tokens(row,[&](std::size_t t) {
                if (pages[t/64]<0) pages[t/64]=next++;
            });
            // Reverse the compact physical pages; no intentional aliases in
            // performance fixtures. Unreferenced pages are not allocated.
            for (auto& page:pages) if (page>=0) page=next-1-page;
            capacity=std::size_t(next)*64;
        }
        const auto output=rows.size()*shape.query_heads*shape.dim;
        blocked=gqa_blocked_scratch(shape,rows,!pages.empty(),mode,o.cores);
        original_floats=gqa_host_scratch_floats(shape,mode,visible,o.cores);
        const auto bytes=std::uint64_t(capacity)*shape.kv_heads*shape.dim*2*sizeof(float)
            +std::uint64_t(4*output+original_floats+blocked.worker_floats)*sizeof(float)
            +visible*sizeof(std::size_t)+blocked.runs*sizeof(GqaBlockRun)
            +displacement+(16+16ull*o.cores)*MiB;
        budget(bytes,o);
        k.resize(capacity*shape.kv_heads*shape.dim);v.resize(k.size());
        ref.resize(output);out.resize(output);q.resize(2*output);
        std::mt19937 rng(o.seed);
        for (auto* data:{&k,&v,&q}) for (auto& x:*data)
            x=float(int(rng()%2001)-1000)/701;

        // Independent token-wise union for traffic accounting. The run
        // counts use the actual physical mapping/row masks, not a dense
        // prefix assumption or a guess from selected-group overlap.
        for (std::size_t r=0;r<rows.size();r+=2) {
            std::vector<std::size_t> a,b,combined;
            detail::gqa_tokens(rows[r],[&](std::size_t t){a.push_back(t);});
            if (r+1<rows.size()) detail::gqa_tokens(rows[r+1],[&](std::size_t t){b.push_back(t);});
            std::set_union(a.begin(),a.end(),b.begin(),b.end(),std::back_inserter(combined));
            unsigned previous_mask=0;
            std::size_t previous_slot=0;
            for (auto t:combined) {
                unsigned mask=unsigned(std::binary_search(a.begin(),a.end(),t))
                    +2*unsigned(std::binary_search(b.begin(),b.end(),t));
                const auto slot=detail::gqa_slot(t,pages,capacity);
                if (mask!=previous_mask || slot!=previous_slot+1) ++runs_total;
                previous_mask=mask;previous_slot=slot;
            }
            union_total+=combined.size();
        }
    }
    GqaKv kv() const {return {k,v,pages};}
};

void run_case(GqaShape shape,Case c,const Options& o,Workers& workers,ReadProxy& proxy) {
    const unsigned tile=o.tile?o.tile:8;
    const auto mode=tile==4?GqaHostMode::shared4:GqaHostMode::shared8;
    if (!gqa_blocked_available(shape,mode)) return;
    Fixture f(shape,c,mode,o);
    std::vector<std::size_t> slots(f.visible);
    std::vector<GqaBlockRun> runs(f.blocked.runs);
    F original(f.original_floats),blocked(f.blocked.worker_floats);
    auto call=[&](unsigned m,std::span<float> y) {
        if (m==1) gqa_attention_blocked(shape,f.kv(),f.rows,f.q,y,{runs,blocked},workers,{},mode);
        else gqa_attention_host(shape,f.kv(),f.rows,f.q,y,{slots,original},workers,{},mode);
    };
    call(0,f.ref);
    const auto scratch0=slots.size()*sizeof(std::size_t)+original.size()*sizeof(float);
    const auto scratch1=runs.size()*sizeof(GqaBlockRun)+blocked.size()*sizeof(float);
    const auto ratio=shape.query_heads/shape.kv_heads;
    const auto tiles=shape.kv_heads*(ratio/tile+(ratio%tile!=0));
    const auto bytes_per_token=tiles*shape.dim*2*sizeof(float);
    constexpr const char* names[]{"original","blocked","control"};
    for (bool cold:{false,true}) for (unsigned sample=0;sample<o.samples;++sample)
    for (unsigned repeat=0;repeat<o.repeats;++repeat) for (unsigned i=0;i<3;++i) {
        const unsigned m=(i+sample+repeat)%3;
        // The control is exactly the original call, with a different label.
        if (cold) proxy.run();
        else call(m,f.out);
        const auto start=Clock::now();
        call(m,f.out);
        const auto us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if (!(us>0) || std::memcmp(f.ref.data(),f.out.data(),f.ref.size()*sizeof(float)))
            throw std::runtime_error("blocked GQA timing or exact output mismatch");
        std::cout<<o.cores<<','<<shape.query_heads<<','<<tile<<','<<c.context<<','<<c.rows<<','<<c.overlap
                 <<','<<c.paged<<','<<o.seed<<','<<(cold?"displaced":"warm")<<','<<sample<<','<<repeat
                 <<','<<names[m]<<','<<us<<','<<us/c.rows<<','<<us/f.runs_total
                 <<','<<f.visible_total<<','<<f.union_total<<','<<f.runs_total
                 <<','<<bytes_per_token*(m==1?f.union_total:f.visible_total)
                 <<','<<(m==1?scratch1:scratch0)<<",true\n";
    }
    std::cout<<std::flush;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout<<"gqa_blocked_bench --cores N --ram-mib N [--samples 5] [--repeats 1] [--seed 270103] [--tile 4|8] [--qheads 16|24]\n";
        return 0;
    }
    const auto o=parse(argc,argv);
    if (visible_cpus()<o.cores) throw std::runtime_error("requested crew exceeds visible logical CPUs");
    if (!gqa_blocked_available({16,2,256},GqaHostMode::shared8))
        throw std::runtime_error("AVX2/FMA unavailable");
    budget(displacement+(16+16ull*o.cores)*MiB,o);
    Workers workers(o.cores);
    ReadProxy proxy(workers);
    std::cout<<std::setprecision(9)
             <<"cores,qheads,tile,context,rows,shared_groups,paged,seed,cache,sample,repeat,mode,"
               "total_us,us_per_row,us_per_union_run,visible_tokens,union_tokens,union_runs,logical_kv_bytes,scratch_bytes,exact\n";
    for (unsigned qheads:{16u,24u}) {
        if (o.qheads && qheads!=o.qheads) continue;
        for (auto c:cases) run_case({qheads,2,256},c,o,workers,proxy);
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
