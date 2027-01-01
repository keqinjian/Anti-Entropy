#include "flash/kernels.cuh"
#include "opbench_trial.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>

// Exercise the 2048-cell seam and a sparse history. Time the production
// RoPE + attention launch, excluding restoration of its in-place inputs.
namespace {
using namespace ae;
using namespace ae::bench;

void compare(int gpu,int pos,int bytes) {
    constexpr int rows=512,head=256,kv=2*head,width=24*head,keep=512;
    constexpr int outputs=rows*width,rounds=9;
    cuda::Stream stream;
    std::minstd_rand rng(19);
    auto fill=[&](cuda::Buffer& dst,int count) {
        std::vector<float> data(count);
        for (auto& v:data) v=float(int(rng()%2049)-1024)/1024;
        check(cudaMemcpy(dst.data(),data.data(),count*sizeof(float),cudaMemcpyHostToDevice));
    };
    const int history=(pos+rows)*kv;
    cuda::Buffer original(2*outputs*sizeof(float)),q(2*outputs*sizeof(float)),y(outputs*sizeof(float));
    cuda::Buffer keys(history*sizeof(float)),values(history*sizeof(float)),fresh(rows*kv*sizeof(float));
    cuda::Buffer norm(head*sizeof(float)),groups(rows*keep*sizeof(int));
    fill(original,2*outputs);
    fill(norm,head);
    fill(keys,history);
    fill(values,history);
    std::vector<int> selected(rows*keep);
    for (int i=0;i<rows;++i)
        for (int j=0;j<keep;++j)
            selected[i*keep+j]=j*((pos+i+1)/4)/keep;
    check(cudaMemcpy(groups.data(),selected.data(),selected.size()*sizeof(int),cudaMemcpyHostToDevice));
    // Finish pageable uploads before the nonblocking measurement stream reads them.
    check(cudaStreamSynchronize(nullptr));
    auto* suffix=keys.data<float>()+pos*kv;
    check(cudaMemcpyAsync(fresh.data(),suffix,rows*kv*sizeof(float),cudaMemcpyDeviceToDevice,stream));
    auto restore=[&] {
        check(cudaMemcpyAsync(q.data(),original.data(),2*outputs*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        check(cudaMemcpyAsync(suffix,fresh.data(),rows*kv*sizeof(float),cudaMemcpyDeviceToDevice,stream));
    };
    std::vector<Trial> trials;
    auto add=[&](int window) {
        trials.push_back({window?"wide":"four",[&,window](float* dst) {
            flash::gpu::attention(stream,q.data<float>(),keys.data<float>(),values.data<float>(),groups.data<int>(),
                                  dst,norm.data<float>(),norm.data<float>(),pos,rows,nullptr,nullptr,false,window);
        }});
    };
    add(0);
    if (bytes) add(bytes);
    measure_trials(trials,y.data<float>(),rounds,stream,restore);
    std::vector<float> ref;
    for (auto& trial:trials) {
        restore();
        check(cudaMemsetAsync(y.data(),0xff,outputs*sizeof(float),stream));
        trial.run(y.data<float>());
        auto out=read(y.data<float>(),outputs,stream);
        if (ref.empty()) ref=out;
        int diff=0;
        for (int i=0;i<outputs;++i)
            diff+=!std::isfinite(out[i]) || std::bit_cast<unsigned>(out[i])!=std::bit_cast<unsigned>(ref[i]);
        std::sort(trial.us.begin(),trial.us.end());
        std::cout<<gpu<<','<<pos<<','<<rows<<','<<trial.name<<','<<(trial.name=="wide"?bytes:0)
                 <<','<<trial.us[rounds/2]<<','<<outputs<<','<<diff<<'\n';
        if (diff) throw std::runtime_error("attention output mismatch");
    }
}
}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("ae_flash_attention GPU");
    const int gpu=std::stoi(argv[1]);
    ae::cuda::check(cudaSetDevice(gpu));
    const int bytes=ae::flash::gpu::prepare_attention();
    std::cout<<"gpu,prefix,rows,path,window_bytes,median_us,words,bit_mismatches\n";
    for (int pos:{1792,32768}) compare(gpu,pos,bytes);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
