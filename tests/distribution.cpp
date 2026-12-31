#include "core/resources.hpp"
#include "backends/distribution.cuh"
#include "backends/memory.hpp"
#include "execution/sampling.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <algorithm>
#include <bit>
#include <numeric>

using namespace ae;
using namespace ae::cuda;

int main() try {
    ae::require_cuda_host();
    constexpr float inf=std::numeric_limits<float>::infinity();
    constexpr int vocab=248320;
    Buffer device(vocab*sizeof(float)), answer(sizeof(int)), memory(draw_bytes);
    std::vector<float> data(vocab);
    std::mt19937 rng(123);
    for (auto& x:data) x=float(int(rng()%513)-256)/48;
    auto verify=[&](std::span<const float> row,std::span<const RankedToken> prefix,unsigned k) {
        const int n=int(row.size());
        std::vector<int> order(n);
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+k+1,order.end(),[&](int a,int b) {
            return row[a]!=row[b] ? row[a]>row[b] : a<b;
        });
        for (unsigned i=0;i<=k;++i) {
            if (prefix[i].id!=order[i] ||
                std::bit_cast<unsigned>(prefix[i].logit)!=std::bit_cast<unsigned>(row[order[i]]))
                throw std::runtime_error("ranked score or ID mismatch");
        }
        for (auto p:{.9f,1.f}) {
            Sampling config{.6f,p,k};
            Sampler full(config),compact(config);
            const auto id=full.sample(row);
            if (compact.try_ranked(prefix)!=id || compact.preview()!=full.preview())
                throw std::runtime_error("ranked draw mismatch");
        }
    };
    auto ranked=[&](int n,unsigned k,int rows=1) {
        check(cudaMemcpy(device.data(),data.data(),rows*n*sizeof(float),cudaMemcpyHostToDevice));
        auto* result=rank_logits(device.data<float>(),n,k+1,memory.data(),nullptr,rows);
        std::vector<RankedToken> prefix(rows*(k+1));
        check(cudaMemcpy(prefix.data(),result,prefix.size()*sizeof(RankedToken),cudaMemcpyDeviceToHost));
        for (int i=0;i<rows;++i)
            verify(std::span(data).subspan(i*n,n),std::span(prefix).subspan(i*(k+1),k+1),k);
    };
    ranked(vocab,20);
    ranked(vocab,rank_limit);
    ranked(rank_tile+1,2,2);
    ranked(vocab/3,20,3);
    auto run=[&](int n,Sampling config,int trials=4) {
        check(cudaMemcpy(device.data(),data.data(),n*sizeof(float),cudaMemcpyHostToDevice));
        Sampler cpu(config);
        auto random=cpu.preview();
        for (int i=0;i<trials;++i) {
            Draw d{config.temperature,config.top_p,config.top_k,Sampler::uniform(random)};
            sample_logits(device.data<float>(),answer.data<int>(),n,d,memory.data(),nullptr);
            int got;
            check(cudaMemcpy(&got,answer.data(),sizeof(got),cudaMemcpyDeviceToHost));
            int ref=cpu.sample(std::span(data).first(n));
            if (got!=ref) throw std::runtime_error("GPU draw mismatch: "+std::to_string(got)+" vs "+std::to_string(ref));
        }
    };
    run(vocab,{.7f,.93f,0});
    run(vocab,{1.2f,1,0});
    run(vocab,{.5f,.9f,40});
    run(vocab,{.7f,1.f,rank_limit});
    run(vocab,{.7f,.93f,rank_limit+1});
    run(257,{.1f,.5f,4});
    std::fill(data.begin(),data.end(),-inf);
    data[4]=data[1000]=data[65535]=data.back()=0;
    data[4]=-0.f;
    ranked(vocab,3);
    data[1000]=1.f;
    ranked(vocab,4);
    data[1000]=0.f;
    run(vocab,{.7f,.5f,0});
    run(vocab,{1,1,3});
    run(vocab,{1,1,5});
    data[111]=std::numeric_limits<float>::quiet_NaN();
    check(cudaMemcpy(device.data(),data.data(),vocab*sizeof(float),cudaMemcpyHostToDevice));
    sample_logits(device.data<float>(),answer.data<int>(),vocab,{1,.9f,40,.73},memory.data(),nullptr);
    int id;
    check(cudaMemcpy(&id,answer.data(),sizeof(id),cudaMemcpyDeviceToHost));
    if (id!=-2) throw std::runtime_error("lost non-finite logit");
    auto* invalid=rank_logits(device.data<float>(),vocab,21,memory.data(),nullptr);
    RankedToken first;
    check(cudaMemcpy(&first,invalid,sizeof(first),cudaMemcpyDeviceToHost));
    if (first.id!=111 || !std::isnan(first.logit)) throw std::runtime_error("lost non-finite ranked logit");
    std::cout<<"GPU draws matched host reference\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
