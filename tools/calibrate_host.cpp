// Measure the host kernels that compete with DMA. Report packed input GB/s,
// not expanded FLOPs. The optional probe does not open model files.
#include "backends/cpu_experts.hpp"
#include "backends/cpu_features.hpp"
#include "core/resources.hpp"
#include "flash/matrix.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <numeric>
#include <string_view>

namespace {
using namespace ae;
constexpr unsigned count=16;
using Rates=std::array<double,4>;

template<class Run>
Rates sample(std::size_t bytes,Run&& run) {
    Rates rates{};
    unsigned rows=1;
    for (auto& rate:rates) {
        rows*=2;
        std::array<double,5> times;
        for (double& t:times) {
            auto start=std::chrono::steady_clock::now();
            run(rows);
            t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        }
        std::sort(times.begin(),times.end());
        rate=double(bytes)*count/(times[2]*1e9);
    }
    return rates;
}

Rates q6(unsigned workers) {
    constexpr unsigned width=2048,hidden=512,plane=width*hidden/256*210;
    std::vector<unsigned char> data(count*3*plane,0x24);
    std::vector<float> x(count*16*width,0.25f),gate(count*16*hidden*2),out(x.size());
    std::array<int,count*16> indices;
    std::iota(indices.begin(),indices.end(),0);
    cpu::ExpertPool pool(workers);
    return sample(3*plane,[&](unsigned rows) {
        std::array<cpu::ExpertJob,count> jobs;
        for (unsigned i=0;i<count;++i) {
            auto* p=data.data()+i*3*plane;
            jobs[i]={p,p+plane,p+2*plane,{indices.data()+i*rows,rows}};
        }
        pool.submit_gates(jobs,indices,x.data(),gate.data());
        pool.wait();
        pool.submit_down(jobs,gate.data(),out.data());
        pool.wait();
    });
}

Rates iq3(unsigned workers) {
    using namespace flash;
    using namespace flash::detail;
    // Representative routed projections for Q8G. Runtime may mix encodings.
    auto format=[](std::string_view name)->const quant::Codec& {
        for (auto& c:quant::codecs) if (c.name==name) return c;
        throw std::logic_error("missing CPU probe codec");
    };
    const auto& gate=format("IQ3_S");
    const auto& down=format("IQ4_NL");
    const unsigned head=width*hidden/gate.width*gate.bytes;
    const auto bytes=2*head+width*hidden/down.width*down.bytes;
    std::vector<Byte> data(count*bytes,0x24);
    std::vector<float> x(count*16*width,0.25f),mid(count*16*hidden*2),out(x.size());
    Workers team(workers);
    return sample(bytes,[&](unsigned rows) {
        project_groups<hidden>(team,{},2*count,[&](unsigned i,unsigned lo,unsigned hi) {
            Projection{gate,width,hidden,data.data()+i/2*bytes+(i%2)*head}
                .rows(lo,hi,rows,x.data()+i/2*rows*width,mid.data()+i*rows*hidden);
        });
        project_groups<width>(team,{},count,[&](unsigned i,unsigned lo,unsigned hi) {
            Projection{down,hidden,width,data.data()+i*bytes+2*head}
                .rows(lo,hi,rows,mid.data()+2*i*rows*hidden,out.data()+i*rows*width);
        });
    });
}
}

std::array<double,4> expert_rates(const char* family,unsigned cores) {
    if (cores<4 || !ae::cpu::supports_avx2()) return {};
    ae::limit_cores(cores);
    if (std::string_view(family)=="q6") return q6(cores-2);
    if (std::string_view(family)=="iq3") return iq3(cores-3);
    throw std::invalid_argument("unknown expert probe format");
}
