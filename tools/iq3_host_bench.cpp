// Synthetic original-GGUF IQ3 projection experiment; no model or GPU.
// See README-iq3-host.md for the separate ISA compilation and CPU affinity.
#include "backends/cpu_features.hpp"
#include "backends/cpu_projection.detail.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace {
using namespace ae;
using namespace ae::cpu::projection_detail;
using Clock=std::chrono::steady_clock;
using Kernel=void(*)(const View&,std::size_t,std::size_t);
constexpr std::size_t MiB=1<<20;
constexpr std::size_t displacement=128*MiB;
volatile std::uint64_t observed=0;

struct Options { unsigned cores=0,samples=5,repeats=3,seed=270102,cols=0; };
unsigned number(std::string_view text,unsigned max) {
    unsigned x=0;
    const auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),x);
    if (ec!=std::errc{} || end!=text.data()+text.size() || !x || x>max)
        throw std::invalid_argument("invalid benchmark option");
    return x;
}
Options parse(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;i+=2) {
        if (i+1==argc) throw std::invalid_argument("missing benchmark option value");
        const std::string_view key=argv[i],value=argv[i+1];
        if (key=="--cores") o.cores=number(value,256);
        else if (key=="--samples") o.samples=number(value,31);
        else if (key=="--repeats") o.repeats=number(value,9);
        else if (key=="--cols") {
            o.cols=number(value,2048);
            if (o.cols!=512 && o.cols!=2048) throw std::invalid_argument("cols must be 512 or 2048");
        }
        else if (key=="--seed") o.seed=number(value,1000000000);
        else throw std::invalid_argument("unknown benchmark option");
    }
    if (!o.cores || o.samples<3) throw std::invalid_argument("--cores required, samples >=3");
    return o;
}
unsigned visible_cpus() {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0,sizeof(mask),&mask)!=0)
        throw std::runtime_error("cannot verify CPU affinity");
    return CPU_COUNT(&mask);
#else
    return std::thread::hardware_concurrency();
#endif
}

// Full sequential read over an independently allocated array. It provides
// both a cache-displacement proxy and a measured read bandwidth reference.
// Not a guarantee that the last-level cache or a model file is cold.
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
        observed=std::accumulate(sums.begin(),sums.end(),std::uint64_t{0});
    }
    double bandwidth() {
        run(); // fault in the reader threads before timing
        std::vector<double> times;
        for (int i=0;i<7;++i) {
            const auto start=Clock::now();
            run();
            times.push_back(std::chrono::duration<double>(Clock::now()-start).count());
        }
        std::sort(times.begin(),times.end());
        return double(displacement)/times[times.size()/2]/1e9;
    }
};

struct Fixture {
    Format format;
    unsigned cols,channels,rows;
    std::size_t pitch;
    std::vector<Byte> storage;
    std::vector<float> input,ref,out;
    Fixture(std::string_view encoding,unsigned k,unsigned m,unsigned n,unsigned seed,bool clustered)
        :format(ae::cpu::projection_detail::format(encoding)),cols(k),channels(m),rows(n),
         pitch(cols/format.width*format.bytes),storage(channels*pitch+1),
         input(rows*cols),ref(rows*channels),out(ref.size()) {
        std::mt19937 rng(seed);
        auto* w=storage.data()+1; // intentionally unaligned, as in the existing reference test.
        for (std::size_t offset=0;offset<channels*pitch;offset+=format.bytes) {
            auto* p=w+offset;
            for (unsigned i=0;i<format.bytes;++i) p[i]=Byte(rng());
            const auto d=std::uint16_t(0x2000u+(rng()%0x1800u)+(rng()%2?0x8000u:0u));
            const auto scale_offset=format.kind==Kind::Q6?208u:0u;
            p[scale_offset]=Byte(d);p[scale_offset+1]=Byte(d>>8);
            if (format.kind!=Kind::Q6) for (unsigned i=0;i<64;++i) {
                // Uniform codebook or a separate concentrated synthetic
                // distribution; neither purports to be a real model histogram.
                const unsigned codes=format.kind==Kind::IQ3_S?512:256;
                const unsigned j=clustered && rng()%5!=0?rng()%16:rng()%codes;
                p[2+i]=Byte(j);
                if (format.kind==Kind::IQ3_S)
                    p[66+i/8]=Byte((p[66+i/8]&~(1u<<(i%8))) | ((j>>8)<<(i%8)));
            }
        }
        std::mt19937 activation(seed^0x8F03A129u);
        for (auto& x:input) x=float(int(activation()%257)-128)/128.f;
    }
    View view(float* dst) const {
        return {format,cols,channels,pitch,rows,channels,storage.data()+1,input.data(),dst};
    }
    void execute(Workers& workers,Kernel kernel,float* dst) {
        const auto v=view(dst);
        workers.chunks(channels,[&](unsigned first,unsigned last){ kernel(v,first,last); });
    }
    void verify() const {
        if (std::memcmp(ref.data(),out.data(),ref.size()*sizeof(float)))
            throw std::runtime_error("candidate differs from original packed projection");
    }
};

void run_case(Workers& workers,ReadProxy& reader,double bandwidth,const Options& o,
              std::string_view encoding,unsigned cols,unsigned channels,unsigned rows,bool clustered) {
    Fixture f(encoding,cols,channels,rows,o.seed,clustered);
    f.execute(workers,avx2,f.ref.data());
    const bool iq=f.format.kind!=Kind::Q6;
    if (iq) {
        f.execute(workers,avx2_iq3_reuse,f.out.data());
        f.verify(); // each timed mode below must also match bitwise.
    }
    const std::size_t count=iq?2:1;
    constexpr Kernel kernels[]={avx2,avx2_iq3_reuse};
    const std::size_t scratch_bytes=iq && rows>4 && cols<=iq3_reuse_columns
        ? iq3_reuse_columns*sizeof(float)*workers.size():0;
    for (bool cold:{false,true}) for (unsigned sample=0;sample<o.samples;++sample)
    for (unsigned repeat=0;repeat<o.repeats;++repeat) {
        for (std::size_t j=0;j<count;++j) {
            const auto mode=(j+sample+repeat)%count;
            const auto kernel=kernels[mode];
            if (cold) reader.run();
            else f.execute(workers,kernel,f.out.data()); // warm identical code and weight views
            const auto start=Clock::now();
            f.execute(workers,kernel,f.out.data());
            const auto us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (!(us>0)) throw std::runtime_error("invalid projection timer");
            f.verify();
            // Minimum time if a sequential reader delivered the packed
            // matrix exactly once. This is a bandwidth proxy, not DRAM
            // counters or a claim about how many times the cache missed.
            const auto packed=f.channels*f.pitch;
            std::cout<<o.cores<<','<<encoding<<','<<cols<<','<<channels<<','<<rows
                     <<','<<(clustered?"clustered":"uniform")<<','<<(cold?"displaced":"warm")<<','<<o.seed
                     <<','<<sample<<','<<repeat<<','<<(mode?"experiment":"original")<<','<<us<<','<<us/rows
                     <<','<<packed<<','<<bandwidth<<','<<double(packed)/bandwidth/1000.
                     <<','<<(mode?scratch_bytes:0)<<",true\n";
        }
    }
    std::cout<<std::flush;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout<<"iq3_host_bench --cores N [--samples 5] [--repeats 3] [--seed 270102] [--cols 512|2048]\n";
        return 0;
    }
    const auto o=parse(argc,argv);
    if (!ae::cpu::supports_avx2()) throw std::runtime_error("AVX2/FMA unavailable; experiment refused");
    if (visible_cpus()<o.cores) throw std::runtime_error("requested workers exceed visible logical CPUs");
    Workers workers(o.cores);
    ReadProxy reader(workers);
    const auto bandwidth=reader.bandwidth();
    if (!(bandwidth>0)) throw std::runtime_error("invalid read proxy bandwidth");
    std::cout<<std::setprecision(9)
             <<"cores,encoding,cols,channels,input_rows,distribution,cache,seed,sample,repeat,mode,total_us,us_per_row,"
               "packed_bytes,read_proxy_gbps,packed_read_floor_us,extra_scratch_bytes,exact\n";
    // Qwen4 35B A3B routed Gate/Up and Down dimensions.
    for (auto encoding:{"IQ3_S","IQ3_XXS","Q6_K"})
        for (auto cols:{512u,2048u}) {
            if (o.cols && o.cols!=cols) continue;
            const auto channels=1048576u/cols;
            for (auto rows:{1u,2u,5u,8u,32u})
                for (bool clustered:{false,true}) {
                    if (clustered && std::string_view(encoding)=="Q6_K") continue;
                    run_case(workers,reader,bandwidth,o,encoding,cols,channels,rows,clustered);
                }
        }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
