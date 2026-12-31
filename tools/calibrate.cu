// Short, isolated calibration of the devices in the owner's CUDA mask.
#include "core/resources.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

std::array<double,4> expert_rates(const char*,unsigned);

namespace {
constexpr int MiB=1<<20;

void check(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Exercise ordinary data pages, even on devices that compress constant fills.
__host__ __device__ unsigned pattern(unsigned i) {
    unsigned x=(i+1)*0x9e3779b9u;
    return (x^(x>>16))*0x85ebca6bu;
}

__global__ void init_stream(unsigned* dst,int count) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) dst[i]=pattern(i);
}

__global__ void read_stream(const uint4* src,unsigned* sink,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned sum=0;
    for (int k=i;k<size;k+=blockDim.x*gridDim.x) {
        uint4 v=src[k];
        sum+=v.x+v.y+v.z+v.w;
    }
    sink[i]=sum;
}

__global__ void throughput(float* sink,float a) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v[8];
    #pragma unroll
    for (int j=0;j<8;++j) v[j]=float(i+j);
    #pragma unroll 8
    for (int k=0;k<512;++k) {
        #pragma unroll
        for (int j=0;j<8;++j) v[j]=__fmaf_rn(v[j],a,float(j+1));
    }
    float sum=0;
    for (float x:v) sum+=x;
    sink[i]=sum;
}

template<class F>
double rate(double units,F run) {
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    run();
    std::array<float,5> sample{};
    for (float& ms:sample) {
        check(cudaEventRecord(start));
        run();
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        check(cudaEventElapsedTime(&ms,start,end));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    std::sort(sample.begin(),sample.end());
    if (!(sample[2]>0)) throw std::runtime_error("missing CUDA timing");
    return units/(sample[2]*1e6);
}

void measure(int gpu,int mib,int pinned,const std::array<double,4>& rates) {
    check(cudaSetDevice(gpu));
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p,gpu));
    const int bytes=mib*MiB, blocks=p.multiProcessorCount*8, threads=blocks*256;
    uint4 *device,*host,*mapped;
    unsigned* sink;
    check(cudaMalloc(&device,bytes));
    check(cudaMalloc(&sink,threads*sizeof(unsigned)));
    init_stream<<<blocks,256>>>(reinterpret_cast<unsigned*>(device),bytes/4);
    double read=rate(bytes,[&]{ read_stream<<<blocks,256>>>(device,sink,bytes/16); });
    double math=rate(double(threads)*512*16/1000,[&]{
        throughput<<<blocks,256>>>(reinterpret_cast<float*>(sink),0.9999f);
    });
    std::cout<<"{\"sm\":"<<10*p.major+p.minor<<",\"device_mib\":"<<mib
             <<",\"device_gbps\":"<<read<<",\"fp32_tflops\":"<<math;
    if (pinned>0 && p.canMapHostMemory) {
        const int size=pinned*MiB;
        check(cudaHostAlloc(&host,size,cudaHostAllocMapped));
        auto* words=reinterpret_cast<unsigned*>(host);
        for (int i=0;i<size/4;++i) words[i]=pattern(i);
        check(cudaHostGetDevicePointer(&mapped,host,0));
        double copy=rate(size,[&]{ check(cudaMemcpyAsync(device,host,size,cudaMemcpyHostToDevice)); });
        double direct=rate(size,[&]{ read_stream<<<blocks,256>>>(mapped,sink,size/16); });
        std::cout<<",\"pinned_mib\":"<<pinned<<",\"copy_gbps\":"<<copy<<",\"mapped_gbps\":"<<direct;
        check(cudaFreeHost(host));
    }
    if (rates.front()>0) {
        std::cout<<",\"expert_gbps\":[";
        for (int i=0;i<4;++i) std::cout<<(i?",":"")<<rates[i];
        std::cout<<"]";
    }
    std::cout<<"}";
    check(cudaFree(sink));
    check(cudaFree(device));
}
}

int main(int argc,char** argv) try {
    if (argc!=3 && argc!=5) throw std::runtime_error("usage: ae_calibrate DEVICE_MiB PINNED_MiB [q6|iq3 CORES]");
    int mib=std::atoi(argv[1]), pin=std::atoi(argv[2]), n;
    if (mib<4 || mib>128 || pin<0 || pin>mib) throw std::runtime_error("expected 4..128 MiB, pinned <= device");
    ae::require_cuda_host();
    check(cudaGetDeviceCount(&n));
    std::array<double,4> rates{};
    if (argc==5) rates=expert_rates(argv[3],std::atoi(argv[4]));
    std::cout<<"[";
    for (int i=0;i<n;++i) {
        if (i) std::cout<<",";
        measure(i,mib,pin,rates);
    }
    std::cout<<"]\n";
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
