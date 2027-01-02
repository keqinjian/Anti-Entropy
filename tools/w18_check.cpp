// Standalone projection and routed expert check. Build target ae_w18_check.
#include "core/resources.hpp"
#include "backends/memory.hpp"
#include "codec/stq_w18.cuh"
#include "model/stq.hpp"
#include <cuda_fp16.h>
#include <cmath>
#include <iostream>
#include <array>

namespace {
using namespace ae::cuda;
using namespace ae::cuda::w18;
constexpr int words=width*hidden/8;
Matrix view(const uint32_t* base,int p);

// Check per-route outputs before the router's weighted sum. A small raw
// prefix of a layer also works on machines without room for the full pack.
void check_routes(const std::filesystem::path& path,bool sparse) {
    constexpr int rows=128, slots=8;
    const size_t bytes=(sparse?256:slots)*expert_words*sizeof(uint32_t);
    const auto offset=std::filesystem::file_size(path)==bytes ? 0 :
        ae::stq::qwen4_w18(ae::stq::Container(path)).offset;
    std::vector<uint32_t> data(bytes/4);
    ae::BinaryFile(path).read(offset,data.data(),bytes);
    Stream stream;
    std::vector<Routes> routes(rows);
    std::vector<float> input(width*rows),result(rows*slots*width),baseline(result.size());
    // A deterministic spread across one layer. Each row uses six cold
    // experts and two of six hot experts. Eight rows touch 54 unique IDs.
    for (int i=0;i<rows;++i)
        for (int j=0;j<slots;++j) {
            const int id=j<6 ? ((6*i+j)*97)%250 : 250+(2*i+j)%6;
            routes[i].ids[j]=sparse?id:(i*3+j)%slots;
        }
    for (size_t i=0;i<input.size();++i) input[i]=float(int((i*71+37)%257)-128)/128;
    Buffer w(bytes),x(input.size()*4),top(rows*sizeof(Routes)),y(result.size()*4),work(routed_scratch_bytes(rows));
    check(cudaMemcpy(w.data(),data.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(x.data(),input.data(),input.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(top.data(),routes.data(),rows*sizeof(Routes),cudaMemcpyHostToDevice));
    // Independent FP32 projection path, outside the measured graphs.
    // A single-row candidate may itself select the compensated kernel.
    Buffer mid(2*hidden*sizeof(float));
    auto* gate=mid.data<float>();
    auto* up=gate+hidden;
    for (int i=0;i<rows;++i) for (int j=0;j<slots;++j) {
        const auto* base=w.data<uint32_t>()+routes[i].ids[j]*expert_words;
        const auto* src=x.data<float>()+i*width;
        matvec(view(base,0),src,gate,work.data<float>(),stream);
        matvec(view(base,1),src,up,work.data<float>(),stream);
        swiglu(gate,up,hidden,stream);
        matvec(view(base,2),gate,y.data<float>()+(i*slots+j)*width,work.data<float>(),stream);
    }
    stream.wait();
    check(cudaMemcpy(baseline.data(),y.data(),baseline.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for (int n:{1,2,4,8,rows}) {
        check(cudaMemsetAsync(y.data(),0xff,result.size()*sizeof(float),stream));
        stream.wait();
        Graph g;
        g.record(stream,[&] {
            for (int j=0;j<rows;j+=n)
                routed(w.data<uint32_t>(),x.data<float>()+j*width,top.data<Routes>()+j,
                       y.data<float>()+j*slots*width,n,work.data<float>(),stream);
        });
        g.launch(stream);
        cudaEvent_t start,end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(start,stream));
        for (int i=0;i<8;++i) g.launch(stream);
        check(cudaEventRecord(end,stream));
        stream.wait();
        float ms;
        check(cudaEventElapsedTime(&ms,start,end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        check(cudaMemcpy(result.data(),y.data(),result.size()*4,cudaMemcpyDeviceToHost));
        double err=0,norm=0;
        for (size_t i=0;i<result.size();++i) {
            const double d=double(result[i])-baseline[i];
            err+=d*d;
            norm+=double(baseline[i])*baseline[i];
        }
        double rel=std::sqrt(err/norm);
        std::cout<<"routes="<<n<<" us_per_row="<<1000*ms/(8*rows)<<" relative_l2="<<rel<<'\n';
        if (!(rel<1e-5)) throw std::runtime_error("W18 route verification mismatch");
    }
}

Matrix view(const uint32_t* base,int p) {
    const int k=p==2?hidden:width, n=p==2?width:hidden;
    auto scale=reinterpret_cast<const uint16_t*>(base+3*words)+p*(k+n);
    return {base+p*words,scale,scale+k,k,n};
}

float half_value(uint16_t bits) { return __half2float(__half_raw{bits}); }

// Evaluate the normalized transform as a dense matrix, independently of
// the GPU butterflies. Use double throughout except the PAIR1 roundings.
std::vector<double> hadamard(const std::vector<double>& v) {
    std::vector<double> out(v.size());
    for (unsigned i=0;i<v.size();++i)
        for (unsigned j=0;j<128;++j) {
            const double a=v[(i&~127u)+j];
            out[i]+=(std::popcount(i&j)%2?-a:a)/std::sqrt(128.);
        }
    return out;
}

double element(const uint32_t* tile,int row,int col) {
    const int lane=4*(col%8)+(row%8)/2;
    const int pair=(col/8)*2+row/8;
    const uint64_t ring=uint64_t(tile[(lane+31)%32])<<32 | tile[lane];
    const uint32_t code=(ring>>(24-pair*8))&0x3ffff;
    const uint32_t hash=code*0xe2c7fc0du;
    const uint32_t bits=row%2 ? std::rotl(hash,19)&0x8f118fc9u : hash&0x8f408fa0u;
    const float sum=half_value(uint16_t(bits))+half_value(uint16_t(bits>>16));
    return __half2float(__float2half(4096.f*__half2float(__float2half(sum))));
}

std::vector<double> reference(Matrix w,const std::vector<float>& input) {
    std::vector<double> x(w.inputs),y(w.outputs);
    for (int i=0;i<w.inputs;++i) x[i]=double(input[i])*half_value(w.input_scale[i]);
    x=hadamard(x);
    for (int j=0;j<w.outputs;++j)
        for (int i=0;i<w.inputs;++i) {
            const int tile=((j/32)*(w.inputs/16)+i/16)*2+(j/16)%2;
            y[j]+=element(w.tiles+32*tile,i%16,j%16)*x[i];
        }
    y=hadamard(y);
    for (int j=0;j<w.outputs;++j) y[j]*=half_value(w.output_scale[j]);
    return y;
}

// Rotate 64 expert payloads to measure beyond L2. Each replay computes
// three independent projections on the same inputs, including both transforms.
void benchmark(const std::filesystem::path& path,ae::stq::Section data) {
    constexpr int experts=64, chunk=8, max_rows=8;
    const size_t stride=data.bytes/10240;
    std::vector<uint32_t> raw(experts*stride/4);
    ae::BinaryFile(path).read(data.offset,raw.data(),experts*stride);
    Buffer weights(experts*stride),scratch(scratch_floats(hidden,width,max_rows)*sizeof(float));
    check(cudaMemcpy(weights.data(),raw.data(),experts*stride,cudaMemcpyHostToDevice));
    std::vector<float> input(width*max_rows);
    for (size_t i=0;i<input.size();++i) input[i]=float(int((i*71+37)%257)-128)/128;
    Buffer x(input.size()*sizeof(float));
    check(cudaMemcpy(x.data(),input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
    Stream s;
    cudaEvent_t start,end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int rows:{1,2,3,4,5,6,7,8}) {
        const size_t count=experts*rows*(width+2*hidden);
        Buffer y(count*sizeof(float));
        std::vector<float> baseline(count),result(count);
        auto measure=[&](bool batch,std::vector<float>& host) {
            std::array<Graph,experts/chunk> graphs;
            for (int i=0;i<experts;i+=chunk) graphs[i/chunk].record(s,[&] {
                float* dest=y.data<float>()+i*rows*(width+2*hidden);
                for (int e=i;e<i+chunk;++e) for (int p=0;p<3;++p) {
                    const auto w=view(weights.data<uint32_t>()+e*stride/4,p);
                    if (batch) project(w,x.data<float>(),dest,rows,scratch.data<float>(),s);
                    else for (int j=0;j<rows;++j)
                        matvec(w,x.data<float>()+j*w.inputs,dest+j*w.outputs,scratch.data<float>(),s);
                    dest+=rows*w.outputs;
                }
            });
            for (auto& graph:graphs) graph.launch(s);
            check(cudaEventRecord(start,s));
            constexpr int repeats=4;
            for (int t=0;t<repeats;++t) for (auto& graph:graphs) graph.launch(s);
            check(cudaEventRecord(end,s));
            s.wait();
            float ms;
            check(cudaEventElapsedTime(&ms,start,end));
            check(cudaMemcpy(host.data(),y.data(),count*sizeof(float),cudaMemcpyDeviceToHost));
            return 1000*ms/(experts*repeats);
        };
        const auto single=measure(false,baseline);
        check(cudaMemsetAsync(y.data(),0xff,count*sizeof(float),s));
        s.wait();
        const auto batch=measure(true,result);
        double err=0,norm=0;
        for (size_t j=0;j<count;++j) {
            const double d=double(result[j])-baseline[j];
            err+=d*d;
            norm+=double(baseline[j])*baseline[j];
        }
        const double rel=std::sqrt(err/norm);
        std::cout<<"rows="<<rows<<" serial_us="<<single<<" joint_us="<<batch
                 <<" speedup="<<single/batch<<" relative_l2="<<rel<<'\n';
        if (!(rel<1e-5)) throw std::runtime_error("W18 verification mismatch");
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv)
#else
int main(int argc,char** argv)
#endif
try {
    if (argc<2 || argc>3) throw std::runtime_error("usage: w18_check pack.basalt [0..10239|--bench|--routes|--sparse-routes]");
    ae::require_cuda_host();
    if (argc==3 && (std::filesystem::path(argv[2])=="--routes" || std::filesystem::path(argv[2])=="--sparse-routes")) {
        check_routes(argv[1],std::filesystem::path(argv[2])=="--sparse-routes");
        return 0;
    }
    const auto data=ae::stq::qwen4_w18(ae::stq::Container(argv[1]));
    if (argc==3 && std::filesystem::path(argv[2])=="--bench") {
        benchmark(argv[1],data);
        return 0;
    }
    const int id=argc==3 ? std::stoi(argv[2]) : 0;
    if (id<0 || id>=10240) throw std::runtime_error("invalid expert");
    const size_t stride=data.bytes/10240;
    std::vector<uint32_t> host(stride/4);
    ae::BinaryFile(argv[1]).read(data.offset+stride*id,host.data(),stride);
    Buffer device(stride),x(width*sizeof(float)),y(width*sizeof(float)),
           scratch(scratch_floats(hidden,width)*sizeof(float));
    check(cudaMemcpy(device.data(),host.data(),stride,cudaMemcpyHostToDevice));
    for (int p=0;p<3;++p) {
        const auto w=view(host.data(),p);
        std::vector<float> input(w.inputs),result(w.outputs);
        for (int i=0;i<w.inputs;++i) input[i]=float((i*71+37)%257-128)/128;
        const auto ref=reference(w,input);
        check(cudaMemcpy(x.data(),input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
        matvec(view(device.data<uint32_t>(),p),x.data<float>(),y.data<float>(),scratch.data<float>(),nullptr);
        check(cudaMemcpy(result.data(),y.data(),result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        double error=0,energy=0;
        for (int j=0;j<w.outputs;++j) {
            const double diff=result[j]-ref[j];
            error+=diff*diff;
            energy+=ref[j]*ref[j];
        }
        const double relative=std::sqrt(error/energy);
        std::cout<<"expert="<<id<<" projection="<<p<<" y0="<<ref[0]<<" relative_l2="<<relative<<'\n';
        if (!(relative<1e-5)) return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
