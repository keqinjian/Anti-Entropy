// Offline CPU-only streaming baseline. Logical traffic, not measured DRAM traffic.
#include "core/resources.hpp"
#include "core/workers.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace ae;
using Clock = std::chrono::steady_clock;
constexpr uint64_t small_bytes = 256 * 1024;
constexpr uint64_t max_mib = 1024;

struct Options {
    unsigned cores = 0;
    uint64_t ram_mib = 0, large_mib = 32, work_mib = 128;
    unsigned repeats = 5;
};

uint64_t number(std::string_view text, uint64_t max) {
    uint64_t n = 0;
    const auto result = std::from_chars(text.data(), text.data()+text.size(), n);
    if (result.ec != std::errc{} || result.ptr != text.data()+text.size() || !n || n > max)
        throw std::invalid_argument("invalid positive numeric argument");
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i=1; i<argc; i+=2) {
        const std::string_view key = argv[i];
        if (i+1 == argc) throw std::invalid_argument("missing argument value");
        const std::string_view value = argv[i+1];
        if (key == "--cores") o.cores = unsigned(number(value, std::numeric_limits<unsigned>::max()));
        else if (key == "--ram-mib") o.ram_mib = number(value, 1ull<<32);
        else if (key == "--large-mib") o.large_mib = number(value, max_mib);
        else if (key == "--work-mib") o.work_mib = number(value, max_mib);
        else if (key == "--repeats") o.repeats = unsigned(number(value, 20));
        else throw std::invalid_argument("unknown argument");
    }
    if (!o.cores || !o.ram_mib || o.repeats < 3)
        throw std::invalid_argument("--cores and --ram-mib required; repeats must be >=3");
    return o;
}

constexpr unsigned lower_power(unsigned n) {
    return n ? std::bit_floor(n-1) : 0;
}

static_assert(lower_power(0)==0 && lower_power(1)==0 && lower_power(3)==2 &&
              lower_power(8)==4 && lower_power(17)==16 &&
              lower_power(129)==128 &&
              lower_power(std::numeric_limits<unsigned>::max())==
                  (1u << (std::numeric_limits<unsigned>::digits-1)));

constexpr std::vector<unsigned> core_counts(unsigned max) {
    if (!max) return {};
    std::vector<unsigned> counts{max};
    for (unsigned n=lower_power(max); n; n>>=1) counts.push_back(n);
    return counts;
}

static_assert(core_counts(129)==std::vector<unsigned>{129,128,64,32,16,8,4,2,1});
static_assert(core_counts(128)==std::vector<unsigned>{128,64,32,16,8,4,2,1});

unsigned value(unsigned i) {
    return 1 + i % 251; // Nonuniform and exactly summable in uint64_t.
}

// Warm-up and output checking are outside measured time. Dispatch overhead is
// included, which matters for small working sets.
bool measure(Workers& team, uint64_t bytes, uint64_t work_bytes,
             unsigned repeat, bool copy) {
    const auto n = unsigned(bytes / sizeof(uint32_t));
    const auto passes = (work_bytes + bytes - 1) / bytes;
    std::vector<uint32_t> src(n), dst(copy ? n : 0);
    std::vector<uint64_t> sums(team.size());
    team.run([&](unsigned id) {
        const auto lo=uint64_t(n)*id/team.size(), hi=uint64_t(n)*(id+1)/team.size();
        for (auto i=lo; i<hi; ++i) src[i]=value(unsigned(i));
    });
    const auto groups = uint64_t(n) / 251, tail = uint64_t(n) % 251;
    const auto expected = groups*251*252/2 + tail*(tail+1)/2;
    auto dispatch = [&] {
        team.run([&](unsigned id) {
            const auto lo = uint64_t(n)*id/team.size(), hi = uint64_t(n)*(id+1)/team.size();
            if (copy) {
                std::copy(src.begin()+lo,src.begin()+hi,dst.begin()+lo);
            } else {
                uint64_t sum = 0;
                for (auto i=lo; i<hi; ++i) sum += src[i];
                sums[id] = sum;
            }
        });
    };
    auto check = [&] {
        if (copy) return src==dst;
        uint64_t total = 0;
        for (auto sum: sums) total+=sum;
        return total==expected;
    };
    std::vector<double> times;
    times.reserve(repeat);
    unsigned failures=0;
    dispatch();
    if (!check()) {
        failures=repeat;
    } else for (unsigned r=0; r<repeat; ++r) {
        const auto start=Clock::now();
        for (uint64_t p=0; p<passes; ++p) dispatch();
        const double sec=std::chrono::duration<double>(Clock::now()-start).count();
        if (sec<=0 || !check()) ++failures;
        else times.push_back(sec);
    }
    std::sort(times.begin(),times.end());
    const auto traffic = passes*bytes*(copy?2:1);
    // A copy has two arrays in the working set; logical read+write bytes
    // explicitly include neither write allocate nor physical bus traffic.
    std::cout << team.size() << ',' << (copy?"copy":"read_sum") << ','
              << (bytes==small_bytes?"small_repeated":"large_sequential") << ','
              << bytes*(copy?2:1) << ',' << work_bytes << ',' << passes << ',' << traffic << ','
              << repeat << ',' << times.size() << ',' << failures << ',';
    if (!times.empty()) {
        const auto k=times.size();
        const double median=(times[(k-1)/2]+times[k/2])/2;
        const double p95=times[(95*k+99)/100-1];
        std::cout << median*1000 << ',' << p95*1000 << ',' << traffic/median/1e9;
    } else std::cout << ",,";
    std::cout << '\n';
    return !failures;
}
}

int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--help") {
            std::cout << "ae_calibrate_cpu --cores N --ram-mib N [--large-mib 32] [--work-mib 128] [--repeats 5]\n";
            return 0;
        }
        const auto o = parse(argc,argv);
        const auto host = ae::probe({});
        const auto max_cores = std::min(o.cores,host.cores);
        if (!max_cores) throw std::runtime_error("no available CPU cores");
        // Reserve 16 MiB per worker plus 16 MiB for runtime/allocator overhead.
        // Allocation is bounded independently of timings; host free is a snapshot,
        // not a guarantee against concurrent processes consuming memory.
        const uint64_t reserve = (16 + 16ull*max_cores)*ae::MiB;
        const uint64_t needed = reserve + 2*o.large_mib*ae::MiB;
        const uint64_t available = std::min(o.ram_mib*ae::MiB,host.free_ram);
        ae::require_budget("CPU calibration RAM",needed,available);
        std::cerr << "requested_cores=" << o.cores << " effective_max_cores=" << max_cores
                  << " ram_budget_bytes=" << available << " reserved_bytes=" << reserve
                  << " peak_arrays_bytes=" << 2*o.large_mib*ae::MiB << '\n';
        std::cout << std::setprecision(9)
                  << "workers,operation,working_set,working_set_bytes,requested_bytes_per_array,passes,logical_bytes,samples_requested,"
                     "samples_valid,samples_failed,median_ms,p95_ms,median_logical_GBps\n";
        bool ok=true;
        // Descending sweep permanently shrinks affinity only in this dedicated
        // process. Each crew is destroyed before changing the mask.
        for (unsigned cores: core_counts(max_cores)) {
            ae::limit_cores(cores,false);
            Workers team(cores);
            for (uint64_t bytes: {small_bytes,o.large_mib*ae::MiB})
                for (bool copy: {false,true})
                    ok=measure(team,bytes,o.work_mib*ae::MiB,o.repeats,copy) && ok;
        }
        return ok?0:1;
    } catch (const std::exception& e) {
        std::cerr << "CPU calibration failed: " << e.what() << '\n';
        return 2;
    }
}
