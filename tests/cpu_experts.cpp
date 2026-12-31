// Real native Q6_K weights. No CUDA dependency or intermediate model copies.
#include "backends/cpu_experts.hpp"
#include "core/binary_file.hpp"
#include "core/resources.hpp"
#include "model/container.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ae::cpu;
using Byte=unsigned char;
constexpr int width=2048, hidden=512, bytes=width*hidden/256*210;

// Independent reference in storage order, accumulating in double.
template<int Cols,class T>
double dot(const void* matrix,int row,const T* x) {
    auto p=static_cast<const Byte*>(matrix)+row*(Cols/256)*210;
    double sum=0;
    for (int i=0;i<Cols;i+=256,p+=210) {
        const int h=p[208]+p[209]*256, e=(h>>10)&31;
        const double d=std::ldexp((h&1023)+(e ? 1024 : 0),e ? e-25 : -24)*(h>=32768 ? -1 : 1);
        for (int j=0;j<128;++j) {
            const int u=(j/64)*128+j%64;
            const int hi=p[128+32*(j/64)+j%32]>>(2*((j/32)%2));
            const int v0=(p[j]&15)+((hi&3)<<4)-32;
            const int v1=(p[j]>>4)+(hi&48)-32;
            sum+=d*static_cast<signed char>(p[192+u/16])*v0*x[i+u];
            sum+=d*static_cast<signed char>(p[196+u/16])*v1*x[i+u+64];
        }
    }
    return sum;
}

void verify(std::span<const ExpertJob> jobs,const float* x,float* y) {
    ExpertPool pool(3);
    auto check_stripe=[&](bool file) {
        constexpr int ids[]{3,0,2,1};
        const auto* src=static_cast<const std::byte*>(jobs.front().gate);
        alignas(64) std::byte dst[64*std::size(ids)];
        if (file) {
            // A failed worker must finish before the pinned stripe is reused.
            struct ShortRead {};
            try {
                pool.gather(ids,nullptr,dst,64,[](unsigned,int,std::byte*) { throw ShortRead{}; });
                throw std::runtime_error("expert read failure was lost");
            } catch (const ShortRead&) {}
            pool.gather(ids,nullptr,dst,64,[&](unsigned lane,int id,std::byte* target) {
                if (lane>=4) throw std::runtime_error("expert reader exceeded its core budget");
                std::memcpy(target,src+64*id,64);
            });
        } else pool.gather(ids,src,dst,64);
        for (size_t i=0;i<std::size(ids);++i)
            if (std::memcmp(dst+64*i,src+64*ids[i],64)) throw std::runtime_error("expert stripe mismatch");
    };
    check_stripe(true);
    std::vector<ExpertJob> raw(jobs.begin(),jobs.end());
    for (auto& job:raw) job.down=nullptr;
    std::vector<float> paired(24*width,-1.f);
    pool.run(raw,x,paired.data());
    pool.run(jobs,x,y);
    check_stripe(false);
    double err=0,norm=0,pair_err=0,pair_norm=0;
    bool touched[24]{};
    for (auto& job:jobs) for (int pick:job.order) {
        touched[pick]=true;
        const float* in=x+pick/8*width;
        double h[hidden];
        for (int i=0;i<hidden;++i) {
            const double gate=dot<width>(job.gate,i,in);
            const double up=dot<width>(job.up,i,in);
            const auto* pair=paired.data()+pick*width;
            pair_err+=std::pow(pair[i]-gate,2)+std::pow(pair[hidden+i]-up,2);
            pair_norm+=gate*gate+up*up;
            h[i]=gate/(1+std::exp(-gate))*up;
        }
        for (int i=0;i<width;++i) {
            const double expected=dot<hidden>(job.down,i,h);
            const double delta=y[pick*width+i]-expected;
            err+=delta*delta;
            norm+=expected*expected;
        }
    }
    for (int i=0;i<24*width;++i)
        if (!touched[i/width] && y[i]!=-1) throw std::runtime_error("overwrote an unrelated pick");
    std::cout<<"avx2="<<pool.uses_avx2()<<" rel_l2="<<std::sqrt(err/norm)<<'\n';
    if (!(norm>0 && err<=norm*1e-10)) throw std::runtime_error("CPU expert mismatch");
    if (!(pair_norm>0 && pair_err<=pair_norm*1e-10)) throw std::runtime_error("CPU gate/up mismatch");
}

void prefill(std::span<ExpertJob> bank,bool bench) {
    using clock=std::chrono::steady_clock;
    const int experts=bench ? 24 : 2;
    const int rows=16*experts;
    std::vector<float> x(rows*width),raw(rows*2*hidden),out(rows*width);
    std::vector<int> picks(rows),inputs(rows);
    for (int i=0;i<rows*width;++i) x[i]=float(std::sin(i*.017));
    for (int i=0;i<rows;++i) {
        picks[i]=i;
        inputs[i]=(i*7)%rows;
    }
    ExpertPool pool(bench?6:3);
    std::vector<float> gate_ref(raw.size()),down_ref(out.size());
    auto run=[&](std::span<const ExpertJob> jobs,auto& gates,auto& down) {
        const auto start=clock::now();
        pool.submit_gates(jobs,inputs,x.data(),gates.data());
        pool.wait();
        pool.submit_down(jobs,gates.data(),down.data());
        pool.wait();
        return std::chrono::duration<double,std::micro>(clock::now()-start).count()/experts;
    };
    for (int visits:{1,2,3,4,5,6,8,12,16}) {
        std::array<double,7> us,base;
        for (int i=0;i<(bench?int(us.size()):1);++i) {
            auto jobs=bank.subspan((i+1)*experts%(bank.size()-experts+1),experts);
            for (int j=0;j<experts;++j) jobs[j].order={picks.data()+j*visits,size_t(visits)};
            std::vector<ExpertJob> pairs;
            for (auto job:jobs) {
                auto order=job.order;
                while (!order.empty()) {
                    job.order=order.first(std::min<size_t>(2,order.size()));
                    pairs.push_back(job);
                    order=order.subspan(job.order.size());
                }
            }
            if (i%2) us[i]=run(jobs,raw,out);
            base[i]=run(pairs,gate_ref,down_ref);
            if (!(i%2)) us[i]=run(jobs,raw,out);
            if (raw!=gate_ref || out!=down_ref) throw std::runtime_error("Q6 prefill mismatch");
        }
        if (bench) {
            std::sort(us.begin(),us.end());
            std::sort(base.begin(),base.end());
            std::cout<<"visits="<<visits<<" pair_us="<<base[3]<<" us="<<us[3]<<" speed="<<base[3]/us[3]<<'\n';
        }
    }
}

void benchmark(std::span<ExpertJob> bank,const float* x,float* y) {
    using clock=std::chrono::steady_clock;
    const int order[]{0,1,2,3,4,5,6,7};
    for (unsigned i=0;i<bank.size();++i) bank[i].order={order+i%8,1};
    for (int threads:{1,4,8}) {
        ExpertPool pool(threads);
        for (int n:{1,4,8}) {
            std::array<double,32> us;
            for (int i=-3;i<int(us.size());++i) {
                // Rotate a larger bank to avoid reusing one cache-hot expert.
                auto jobs=bank.subspan((i+3)*n%bank.size(),n);
                const auto start=clock::now();
                pool.run(jobs,x,y);
                if (i>=0) us[i]=std::chrono::duration<double,std::micro>(clock::now()-start).count();
            }
            std::sort(us.begin(),us.end());
            std::cout<<"threads="<<threads<<" experts="<<n<<" median_us="<<us[16]
                     <<" p90_us="<<us[28]<<" GB/s="<<3.*n*bytes/us[16]/1e3<<'\n';
        }
    }
}
}

int main(int argc,char** argv) try {
    if (argc<2) throw std::runtime_error("usage: ae_cpu_experts_test <Qwen4 GGUF shard 1> [--bench]");
    const bool bench=argc==3 && std::string_view(argv[2])=="--bench";
    if (bench) ae::limit_cores(8,false);
    const auto model=ae::inspect(argv[1]);
    ae::BinaryFile file(model.path);
    const int count=bench ? 64 : 2;
    auto load=[&](const char* name) {
        auto& t=model.at(name);
        if (t.type!="Q6_K" || t.bytes!=256ull*bytes) throw std::runtime_error("expected Qwen4 Q6_K");
        std::vector<Byte> data(count*bytes);
        file.read(t.offset,data.data(),data.size());
        return data;
    };
    const auto gate=load("blk.0.ffn_gate_exps.weight");
    const auto up=load("blk.0.ffn_up_exps.weight");
    const auto down=load("blk.0.ffn_down_exps.weight");
    std::vector<ExpertJob> jobs;
    for (int i=0;i<count*bytes;i+=bytes) jobs.push_back({gate.data()+i,up.data()+i,down.data()+i,{}});
    const int first[]{9,6,20},second[]{3};
    jobs[0].order=first;
    jobs[1].order=second;
    std::vector<float> x(3*width),y(24*width,-1);
    for (unsigned i=0;i<x.size();++i) x[i]=float(std::sin(i*.07)+std::cos(i*.17));
    verify({jobs.data(),2},x.data(),y.data());
    if (bench) benchmark(jobs,x.data(),y.data());
    prefill(jobs,bench);
    return 0;
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
