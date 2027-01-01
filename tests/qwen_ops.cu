#include "core/resources.hpp"
#include "backends/memory.hpp"
#include "backends/qwen_ops.cuh"
#include "backends/warp.cuh"
#include "flash/kernels.cuh"
#include "codec/ple.cuh"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace ae::cuda;

template<class T=float>
struct Array {
    Buffer memory;
    size_t size;
    T* data;
    explicit Array(size_t n) : memory(n*sizeof(T)), size(n), data(memory.data<T>()) {}
    void set(const std::vector<T>& src) {
        check(cudaMemcpy(data,src.data(),size*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> dst(size);
        check(cudaMemcpy(dst.data(),data,size*sizeof(T),cudaMemcpyDeviceToHost));
        return dst;
    }
    void compare(const Array& other,const char* label) const {
        if (std::memcmp(read().data(),other.read().data(),size*sizeof(T)))
            throw std::runtime_error(label);
    }
};

std::vector<float> values(size_t n) {
    static std::mt19937 rng(19);
    std::vector<float> v(n);
    for (auto& x : v) x=(int(rng()%1024)-512)/512.f;
    return v;
}

// The SM60 implementation is a signed-byte dot in a modular INT32
// accumulator. GP10x and later run native DP4A over the same edge cases.
__global__ void packed_dot(const int4* inputs,unsigned* outputs) {
    const unsigned i=threadIdx.x;
    const auto x=inputs[i];
    outputs[i]=unsigned(signed_byte_dot(x.x,x.y,x.z));
}
void packed_dots() {
    Array<int4> inputs(32);
    Array<unsigned> outputs(32);
    std::vector<int4> in(32);
    std::vector<unsigned> expected(32);
    const unsigned patterns[]={0,0x80808080u,0x7f7f7f7fu,0x0080ff7fu,0xff010203u,0x817f01feu};
    for (unsigned i=0;i<in.size();++i) {
        const auto a=patterns[i%6], b=patterns[(i/6+i)%6], seed=i%2 ? 0x7fffffffu : 0x80000000u;
        in[i]=make_int4(int(a),int(b),int(seed),0);
        std::int64_t sum=std::int64_t(seed);
        for (unsigned j=0;j<32;j+=8) {
            const int x=int((a>>j)&255), y=int((b>>j)&255);
            sum+=(x<128 ? x : x-256)*(y<128 ? y : y-256);
        }
        expected[i]=unsigned(sum);
    }
    inputs.set(in);
    packed_dot<<<1,32>>>(inputs.data,outputs.data);
    check(cudaGetLastError());
    if (outputs.read()!=expected) throw std::runtime_error("packed signed-byte dot");
}

void paired_flash_route() {
    namespace flash=ae::flash;
    namespace gpu=ae::flash::gpu;
    Array<gpu::Byte> weight(flash::experts);
    Array<const gpu::Byte*> directory(flash::experts);
    std::vector<const gpu::Byte*> addresses(flash::experts);
    for (unsigned id=0;id<flash::experts;++id) addresses[id]=weight.data+id;
    directory.set(addresses);
    for (int n:{2,3}) {
        Array<float> logits(n*flash::experts);
        Array<gpu::Route> serial(n*flash::active),paired(serial.size);
        for (int fixture=0;fixture<3;++fixture) {
            std::vector<float> in(logits.size);
            for (int row=0;row<n;++row) for (unsigned id=0;id<flash::experts;++id) {
                // All equal, repeated cross-row winners from several warps,
                // and underflowed candidates with a single nonzero winner.
                in[row*flash::experts+id]=fixture==0 ? 1.f : fixture==1 ?
                    float((id*17+row*11)%43) : id==unsigned(row) ? 0.f : -1000.f;
            }
            logits.set(in);
            gpu::route(nullptr,logits.data,serial.data,directory.data,n,false);
            gpu::route(nullptr,logits.data,paired.data,directory.data,n,true);
            check(cudaGetLastError());
            auto reference=serial.read(), merged=paired.read();
            for (unsigned i=0;i<reference.size();++i) {
                const auto& got=merged[i];
                unsigned first=0;
                while (reference[first].slot!=reference[i].slot) ++first;
                if (got.slot!=reference[i].slot || got.first!=int(i) || got.pick[0]!=int(i) ||
                    got.gain[0]!=reference[i].gain[0])
                    throw std::runtime_error("paired Flash row ranking");
                int count=0;
                if (first==i) for (unsigned j=i;j<reference.size();++j) {
                    if (reference[j].slot!=reference[i].slot) continue;
                    if (got.pick[count]!=int(j) || got.gain[count]!=reference[j].gain[0])
                        throw std::runtime_error("paired Flash merge order");
                    ++count;
                }
                if (got.count!=count) throw std::runtime_error("paired Flash peer count");
            }
        }
    }
}

void groups() {
    Array<> scores(4096*256);
    auto input=values(scores.size);
    std::fill_n(input.begin(),256*9,1.f); // Tied experts, identical adjacent routes.
    scores.set(input);
    Array<Routes> top(4096);
    route(scores.data,top.data,nullptr,4096);
    auto rows=top.read();
    for (int n : {1,31,32,33,256,257,512,513,1024,2049,4096}) {
        Array<int> offsets(257), order(n*8);
        group_routes(top.data,n,offsets.data,order.data,scores.data,nullptr);
        std::vector<int> expected, start;
        for (int e=0;e<256;++e) {
            start.push_back(int(expected.size()));
            for (int p=0;p<8*n;++p)
                if (rows[p/8].ids[p%8]==e) expected.push_back(p);
        }
        start.push_back(8*n);
        if (order.read()!=expected || offsets.read()!=start)
            throw std::runtime_error("unstable route grouping");
    }
}

// Materialize gates in the original unsplit FP32 order.
__global__ void reference_up(const float* weights,const float* packed,float* gate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float dot=0;
    for (int k=0;k<256;++k) dot=fmaf(weights[k*8192+i%8192],packed[i/8192*256+k],dot);
    gate[i]=dot;
}

void mixed_projection() {
    constexpr int n=257; // One row in the last tile, followed by a guard row.
    Array<> w(256*8192),p(n*256),h(n*8192),gate(n*8192),a((n+1)*2048),b(a.size);
    auto weights=values(w.size);
    weights[0]=256.f; // Exercise large sigmoid denominators as well.
    w.set(weights);
    p.set(values(p.size));
    h.set(values(h.size));
    check(cudaMemset(a.data+n*2048,0xff,2048*sizeof(float)));
    check(cudaMemset(b.data+n*2048,0xff,2048*sizeof(float)));
    reference_up<<<n*8192/256,256>>>(w.data,p.data,gate.data);
    mix(h.data,gate.data,a.data,nullptr,n);
    mix_columns(w.data,p.data,h.data,b.data,nullptr,n);
    check(cudaGetLastError());
    a.compare(b,"fused HC projection");
}

// Reference from before the per-row injection factors were cached.
__global__ void reference_inject(float* h,const float* x,const float* raw) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float scale=1.f/(1.f+expf(-raw[256+i/2048]*0.25f));
    h[i]+=x[i%2048]*(2.f*scale);
}

void batch() {
    constexpr int n=37, width=2048, stride=4*width;
    Array<> gamma(stride), logits(n*256), gate(n*stride), score(n), routed(n*8*width);
    gamma.set(values(stride));
    logits.set(values(logits.size));
    gate.set(values(gate.size));
    score.set(values(n));
    routed.set(values(routed.size));
    Array<unsigned short> conv(stride*4), rows(n*1088);
    std::vector<unsigned short> w(conv.size), raw(rows.size);
    for (int i=0;i<int(w.size());++i) w[i]=0x3000+(i%3072);
    for (int i=0;i<int(raw.size());++i) raw[i]=i%17 ? i*23 : 0x2100+(i%512);
    conv.set(w);
    rows.set(raw);
    Array<int> positions(n);
    std::vector<int> pos(n);
    std::iota(pos.begin(),pos.end(),17);
    positions.set(pos);

    struct State {
        Array<> h{n*stride}, low{n*260}, norm{n*stride}, x{n*width}, value{n*width}, history{9*stride};
        Array<Routes> top{n};
    } a,b;
    a.h.set(values(a.h.size));
    b.h.set(a.h.read());
    a.low.set(values(a.low.size));
    b.low.set(a.low.read());
    a.history.set(values(a.history.size));
    b.history.set(a.history.read());
    Array<> packed(n*256);
    for (int i=0;i<n;++i) {
        float* h=a.h.data+i*stride;
        float* low=a.low.data+i*260;
        auto* top=a.top.data+i;
        auto* value=a.value.data+i*width;
        expand_ple(rows.data+i*1088,value,nullptr);
        apply_ple(h,gate.data+i*stride,value,gamma.data,gamma.data,gamma.data,conv.data,
                  a.history.data,positions.data+i,nullptr);
        norm4(h,gamma.data,a.norm.data+i*stride,nullptr);
        activate_hc(low,nullptr);
        mix(a.norm.data+i*stride,gate.data+i*stride,a.x.data+i*width,nullptr);
        reference_inject<<<stride/256,256>>>(h,a.x.data+i*width,b.low.data+i*260);
        route(logits.data+i*256,top,nullptr);
        merge(h,low,value,score.data+i,routed.data+i*8*width,top,nullptr);
    }
    expand_ple(rows.data,b.value.data,nullptr,n);
    int i=0;
    for (int count : {2,1,34}) {
        apply_ple_batch(b.h.data+i*stride,gate.data+i*stride,b.value.data+i*width,
                        gamma.data,gamma.data,gamma.data,conv.data,b.history.data,pos[i],count,nullptr,
                        nullptr,nullptr,packed.data);
        i+=count;
    }
    norm4(b.h.data,gamma.data,b.norm.data,nullptr,n);
    activate_hc(b.low.data,nullptr,n,packed.data);
    mix(b.norm.data,gate.data,b.x.data,nullptr,n);
    inject(b.h.data,b.x.data,b.low.data,nullptr,n);
    route(logits.data,b.top.data,nullptr,n);
    merge(b.h.data,b.low.data,b.value.data,score.data,routed.data,b.top.data,nullptr,n);
    check(cudaGetLastError());
    a.value.compare(b.value,"Q8_0");
    a.history.compare(b.history,"PLE history");
    a.norm.compare(b.norm,"residual norm");
    a.x.compare(b.x,"mixer output");
    a.top.compare(b.top,"router");
    a.h.compare(b.h,"final residual");
    inject(a.h.data,a.x.data,a.low.data,nullptr,n);
    norm4(a.h.data,gamma.data,a.norm.data,nullptr,n);
    inject_norm4(b.h.data,b.x.data,b.low.data,gamma.data,b.norm.data,nullptr,n);
    a.h.compare(b.h,"fused injection");
    a.norm.compare(b.norm,"fused residual norm");
    auto lo=a.low.read(), compact=packed.read();
    for (int row=0;row<n;++row)
        if (std::memcmp(lo.data()+260*row,compact.data()+256*row,256*sizeof(float)))
            throw std::runtime_error("packed activation");
}
}

int main() try {
    ae::require_cuda_host();
    packed_dots();
    paired_flash_route();
    groups();
    batch();
    mixed_projection();
    std::cout << "Stable grouping through 4096 tokens, 37-row PLE and 257-row HC bit-exact\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
