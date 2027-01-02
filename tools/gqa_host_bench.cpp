// Bounded, synthetic GQA operator experiment; no model or GPU.
#include "backends/cpu_attention_host.hpp"
#include "core/resources.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <cstdint>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace ae;
using namespace ae::cpu;
using Clock=std::chrono::steady_clock;
using F=std::vector<float>;
constexpr std::array modes{GqaHostMode::scalar,GqaHostMode::shared4,
                           GqaHostMode::shared8,GqaHostMode::shared12};

const char* name(GqaHostMode mode) {
    switch (mode) {
        case GqaHostMode::scalar: return "scalar";
        case GqaHostMode::shared4: return "shared4";
        case GqaHostMode::shared8: return "shared8";
        case GqaHostMode::shared12: return "shared12";
    }
    throw std::invalid_argument("invalid benchmark mode");
}

struct Case { std::size_t context,rows; bool paged; };
constexpr Case cases[]{{1,1,false},{16,1,false},{128,1,false},{128,4,false},
                       {512,1,false},{2048,1,false},{2053,1,false},{2055,4,false},
                       {16384,1,false},{262143,1,true}};
struct Options { unsigned cores=0,samples=9,seed=814119; std::uint64_t ram=0; };

unsigned arg(std::string_view s,unsigned max) {
    unsigned n=0;
    auto parsed=std::from_chars(s.data(),s.data()+s.size(),n);
    if (parsed.ec!=std::errc{} || parsed.ptr!=s.data()+s.size() || !n || n>max)
        throw std::invalid_argument("invalid benchmark argument");
    return n;
}

Options parse(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;i+=2) {
        if (i+1==argc) throw std::invalid_argument("missing argument value");
        const std::string_view key=argv[i],value=argv[i+1];
        if (key=="--cores") o.cores=arg(value,std::numeric_limits<unsigned>::max());
        else if (key=="--ram-mib") o.ram=uint64_t(arg(value,1048576))*MiB;
        else if (key=="--samples") o.samples=arg(value,31);
        else if (key=="--seed") o.seed=arg(value,std::numeric_limits<unsigned>::max());
        else throw std::invalid_argument("unknown argument");
    }
    if (!o.cores || !o.ram || o.samples<3)
        throw std::invalid_argument("--cores and --ram-mib required; samples >=3");
    return o;
}

struct Fixture {
    GqaShape shape;
    Case c;
    std::size_t capacity,visible=0;
    std::vector<std::vector<int>> groups;
    std::vector<GqaRow> rows;
    std::vector<int> pages;
    F k,v,q;
    Fixture(GqaShape shape,Case c,unsigned seed,uint64_t budget,unsigned cores):
        shape(shape),c(c),capacity(c.context),groups(c.rows) {
        for (std::size_t r=0;r<c.rows;++r) {
            const auto context=c.context-c.rows+r+1,complete=context/4;
            if (complete>512)
                for (std::size_t j=0;j<512;++j) groups[r].push_back(int(j*complete/512));
            rows.push_back({context-1,groups[r]});
            visible=std::max(visible,gqa_visible_tokens(rows.back()));
        }
        if (c.paged) {
            pages.assign((c.context+63)/64,-1);
            int next=0;
            for (auto row:rows) detail::gqa_tokens(row,[&](std::size_t t) {
                auto& page=pages[t/64];
                if (page<0) page=next++;
            });
            for (auto& page:pages) if (page>=0) page=next-1-page;
            capacity=std::size_t(next)*64;
        }
        std::size_t max_scratch=0;
        for (auto mode:modes) if (gqa_host_available(shape,mode))
            max_scratch=std::max(max_scratch,gqa_host_scratch_floats(shape,mode,visible,cores));
        const auto output=c.rows*shape.query_heads*shape.dim;
        // Budget the actual synthetic arrays and scratch; conservatively
        // reserve 16 MiB per worker + 16 MiB for runtime/metadata/allocator.
        const uint64_t bytes=uint64_t(capacity)*shape.kv_heads*shape.dim*2*sizeof(float)
            +(uint64_t(max_scratch)+4*output)*sizeof(float)+visible*sizeof(std::size_t)
            +(16+16ull*cores)*MiB;
        require_budget("host GQA benchmark RAM",bytes,budget);
        k.resize(capacity*shape.kv_heads*shape.dim);
        v.resize(k.size());
        q.resize(2*output);
        std::mt19937 rng(seed);
        for (auto* data:{&k,&v,&q}) for (auto& x:*data) x=float(int(rng()%2001)-1000)/701;
    }
};

struct Result {
    GqaHostMode mode;
    std::size_t scratch;
    std::vector<double> time,ratio;
};

void run_case(GqaShape shape,Case c,Workers& workers,const Options& o) {
    Fixture f(shape,c,o.seed,o.ram,o.cores);
    const GqaKv kv{f.k,f.v,f.pages};
    F ref(f.q.size()/2),out(ref.size());
    std::vector<std::size_t> slots(f.visible);
    std::vector<Result> results;
    std::size_t max_scratch=0;
    for (auto mode:modes) if (gqa_host_available(shape,mode)) {
        const auto n=gqa_host_scratch_floats(shape,mode,f.visible,o.cores);
        results.push_back({mode,n,{},{}});
        max_scratch=std::max(max_scratch,n);
    }
    F temp(max_scratch);
    auto call=[&](const Result& r,std::span<float> dst) {
        gqa_attention_host(shape,kv,f.rows,f.q,dst,{slots,std::span(temp).first(r.scratch)},
                           workers,{},r.mode);
    };
    auto check=[&] {
        if (std::memcmp(ref.data(),out.data(),ref.size()*sizeof(float)))
            throw std::runtime_error("GQA benchmark candidate differs from scalar");
    };
    call(results.front(),ref);
    for (const auto& r:results) { call(r,out); check(); }
    for (unsigned sample=0;sample<o.samples;++sample) {
        // Rotate mode order, pair identical synthetic input and verify each
        // output separately. Initialization, proof and allocations untimed.
        for (std::size_t j=0;j<results.size();++j) {
            auto& result=results[(j+sample)%results.size()];
            const auto start=Clock::now();
            call(result,out);
            const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if (!(ms>0)) throw std::runtime_error("invalid GQA timer");
            result.time.push_back(ms);
            check();
        }
        const auto baseline=results.front().time.back();
        for (auto& r:results) r.ratio.push_back(baseline/r.time.back());
    }
    for (auto& r:results) {
        std::sort(r.time.begin(),r.time.end());
        std::sort(r.ratio.begin(),r.ratio.end());
        const auto n=r.time.size();
        const auto tile=r.mode==GqaHostMode::shared4 ? 4u : r.mode==GqaHostMode::shared8 ? 8u :
                        r.mode==GqaHostMode::shared12 ? 12u : 1u;
        const auto per_worker=tile==1 ? f.visible : tile*(f.visible+shape.dim);
        std::cout << o.cores << ',' << r.scratch/per_worker << ',' << shape.query_heads << ',' << c.context << ',' << c.rows
                  << ',' << f.visible << ',' << f.capacity << ',' << c.paged << ',' << o.seed
                  << ',' << name(r.mode) << ',' << r.scratch*sizeof(float)+slots.size()*sizeof(std::size_t)
                  << ',' << n << ',' << (r.time[(n-1)/2]+r.time[n/2])/2
                  << ',' << r.time[(95*n+99)/100-1]
                  << ',' << (r.ratio[(n-1)/2]+r.ratio[n/2])/2 << ",true\n";
    }
    std::cout << std::flush;
}
}

int main(int argc,char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << "gqa_host_bench --cores N --ram-mib N [--samples 9] [--seed 814119]\n";
        return 0;
    }
    auto o=parse(argc,argv);
    const auto host=ae::probe({});
    if (host.cores<o.cores) throw std::runtime_error("requested cores not available; benchmark refused");
    o.ram=std::min(o.ram,host.free_ram);
    require_budget("host GQA worker RAM",(16+16ull*o.cores)*MiB,o.ram);
    ae::limit_cores(o.cores,false);
    Workers workers(o.cores);
    std::cout << "cores,active_workers,qheads,context,rows,max_visible,physical_tokens,paged,seed,mode,scratch_bytes,"
                 "valid_samples,median_ms,p95_ms,median_paired_scalar_ratio,exact\n";
    for (std::size_t qheads:{16u,24u}) for (auto c:cases)
        run_case({qheads,2,256},c,workers,o);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
}
