// Offline benchmark for repeated transport. No model weights are modified.
#include "core/resources.hpp"
#include "codec/exponent_pages.cuh"
#include "codec/transfer.hpp"
#include "backends/memory.hpp"
#include "model/container.hpp"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using namespace ae::codec;
using namespace ae::cuda;

struct Device {
    int id;
    Stream stream;
    Buffer buffer;
    static int activate(int id) {
        check(cudaSetDevice(id));
        return id;
    }
    Device(int device,size_t bytes):id(activate(device)),buffer(bytes){}
    ~Device(){ cudaSetDevice(id); }
    Endpoint endpoint() const { return {id,stream}; }
};

void relay(std::ifstream& in,int destination) {
    // Final case replays four K/V banks at the 37,538-row phase boundary.
    constexpr size_t limit=37538ull*512*4,bridge=32ull<<20;
    const auto bytes=size_t(in.tellg());
    if (!bytes || bytes%4) throw std::invalid_argument("expected FP32 data");
    std::vector<unsigned> words(limit/4);
    in.seekg(0);
    const auto n=std::min(limit,bytes)/4;
    in.read(reinterpret_cast<char*>(words.data()),n*4);
    for(size_t i=n;i<words.size();++i) words[i]=words[i-n];
    Device from(0,limit);
    Pinned host(bridge);
    Device to(destination,limit);
    std::vector<unsigned> output(words.size());
    auto upload=[&] {
        check(cudaSetDevice(from.id));
        check(cudaMemcpy(from.buffer.data(),words.data(),limit,cudaMemcpyHostToDevice));
    };
    auto run=[&](size_t bytes,TransferMode mode,TransferProfile* profile=nullptr) {
        return transfer_fp32(to.buffer.data<float>(),from.buffer.data<float>(),bytes/4,
                             to.endpoint(),from.endpoint(),host.data(),bridge,mode,profile);
    };
    auto verify_transfer=[&](size_t bytes){
        check(cudaMemcpy(output.data(),to.buffer.data(),bytes,cudaMemcpyDeviceToHost));
        if(std::memcmp(output.data(),words.data(),bytes)) throw std::runtime_error("packet mismatch");
    };
    upload();
    std::cout<<"raw_bytes,packed_wire_bytes,serial_us,piped_us,packed_us,adaptive_us,"
                "packed_choices,adaptive_wire_bytes,banks\n";
    constexpr size_t lengths[]={64<<10,256<<10,1<<20,4<<20,16<<20,64<<20,limit};
    for(size_t len:lengths) {
        const auto banks=len==limit ? 4 : 1;
        std::vector<double> us[4];
        unsigned choices=0;
        size_t coded=0,adaptive=0;
        for(int i=0;i<28;++i) {
            const int j=i/4%2 ? 3-i%4 : i%4;
            if (i<4) {
                check(cudaSetDevice(to.id));
                check(cudaMemset(to.buffer.data(),0xff,len));
                check(cudaDeviceSynchronize());
            }
            TransferProfile profile;
            const auto begin=std::chrono::steady_clock::now();
            size_t wire=0;
            for (int k=0;k<banks;++k) wire+=run(len,TransferMode(j),&profile).wire;
            const auto elapsed=std::chrono::steady_clock::now()-begin;
            if (j==2) coded=wire;
            if (i<4) verify_transfer(len);
            else {
                choices+=profile.choice==TransferMode::packed;
                if (j==3) adaptive+=wire;
                us[j].push_back(std::chrono::duration<double,std::micro>(elapsed).count());
            }
        }
        std::cout<<len*banks<<','<<coded;
        for(auto& t:us) {
            std::sort(t.begin(),t.end());
            std::cout<<','<<(t[2]+t[3])/2;
        }
        std::cout<<','<<choices<<','<<adaptive/us[3].size()<<','<<banks<<std::endl;
    }
    // Mixed packet, narrow low/high exponent ranges, signed zeros and an
    // odd-length tail, independently of the supplied model sample.
    for(unsigned i=0;i<256;++i) {
        words[i]=i<<23;
        words[256+i]=i|(i%2<<31);
        words[512+i]=0x7f800000u|i|(i%2<<31);
    }
    upload();
    run(limit-12,TransferMode::packed);
    verify_transfer(limit-12);
}

template<class T>
__global__ void verify(const T* words,ExponentView v,int* fail){
    auto i=blockIdx.x*256+threadIdx.x;
    if (words[i]!=v.read<T>(i)) atomicAdd(fail,1);
}
template<class T,bool packed>
__global__ void pair_dot(const T* words,ExponentView v,const float* x,float2* out,int width){
    int j=blockIdx.x*4+threadIdx.y,tid=threadIdx.x;
    float a=0,b=0;
    #pragma unroll 8
    for(int k=tid;k<width;k+=32) {
        unsigned i=j*width+k;
        const auto bits=packed ? v.read<T>(i) : words[i];
        const float w=__uint_as_float(sizeof(T)==2 ? unsigned(bits)<<16 : unsigned(bits));
        a=fmaf(w,x[k],a);
        b=fmaf(w,x[k+width],b);
    }
    for(int d=16;d;d/=2) {
        a+=__shfl_down_sync(0xffffffffu,a,d);
        b+=__shfl_down_sync(0xffffffffu,b,d);
    }
    if (!tid) out[j]={a,b};
}
struct Mapped {
    void* host=nullptr;
    void* device=nullptr;
    template<class T> explicit Mapped(const std::vector<T>& data) {
        if (data.empty()) return;
        const size_t n=data.size()*sizeof(T);
        check(cudaHostAlloc(&host,n,cudaHostAllocMapped));
        std::memcpy(host,data.data(),n);
        check(cudaHostGetDevicePointer(&device,host,0));
    }
    Mapped(const Mapped&)=delete;
    ~Mapped(){if (host) cudaFreeHost(host);}
};
template<class T>
void bench(const std::vector<T>& weights,int cols) {
    const int n=int(weights.size());
    if (n==0 || n%ExponentPage::count || n%(cols*4))
        throw std::runtime_error("expected whole pages and groups of four rows");
    const auto begin=std::chrono::steady_clock::now();
    ExponentStore e;
    e.data.reserve(n*2);
    if(sizeof(T)==4)e.low.reserve(n);
    e.append(weights);
    const auto pack=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    auto upload=[](Buffer& b,const auto& x) {
        size_t size=x.size()*sizeof(x[0]);
        if(size) check(cudaMemcpy(b.data(),x.data(),size,cudaMemcpyHostToDevice));
    };
    Buffer raw(n*sizeof(T)),data(e.data.size()),pages(e.pages.size()*sizeof(ExponentPage)),low(e.low.size()*2);
    upload(raw,weights); upload(data,e.data); upload(pages,e.pages); upload(low,e.low);
    ExponentView v{data.data<unsigned char>(),pages.data<ExponentPage>(),low.data<unsigned short>()};
    Buffer out(8*n/cols),err(4);
    std::vector<float> values(2*cols);
    for(int i=0;i<cols*2;i++) values[i]=float((i*979)%311-100)/100;
    Buffer x(cols*8);
    upload(x,values);
    check(cudaMemset(err.data(),0,4));
    verify<<<n/256,256>>>(raw.data<T>(),v,err.data<int>());
    int errors=0;
    check(cudaMemcpy(&errors,err.data(),4,cudaMemcpyDeviceToHost));
    if(errors) throw std::runtime_error("not lossless");
    std::vector<float2> a(n/cols),b(n/cols);
    cudaEvent_t ev[2];
    for(auto& j:ev) check(cudaEventCreate(&j));
    Mapped hraw(weights),hc(e.data),hl(e.low);
    // The page directory stays on device in both host-backed paths.
    enum Path { resident, mapped, upload_each };
    for(auto mode:{resident,mapped,upload_each}) {
        const bool bulk=mode==upload_each;
        const bool direct=mode==mapped;
        auto* base=direct ? static_cast<T*>(hraw.device) : raw.data<T>();
        const ExponentView src=direct ? ExponentView{static_cast<unsigned char*>(hc.device),v.pages,
            static_cast<unsigned short*>(hl.device)} : v;
        const auto repeat=mode ? 2 : 8;
        auto run=[&](bool coded){
            check(cudaEventRecord(ev[0]));
            for(int i=0;i<repeat;i++) {
                if (bulk) {
                    if (coded) {
                        check(cudaMemcpyAsync(data.data(),hc.host,e.data.size(),cudaMemcpyHostToDevice));
                        if(!e.low.empty()) check(cudaMemcpyAsync(low.data(),hl.host,e.low.size()*2,cudaMemcpyHostToDevice));
                    } else check(cudaMemcpyAsync(raw.data(),hraw.host,n*sizeof(T),cudaMemcpyHostToDevice));
                }
                const auto threads=dim3(32,4);
                if(coded) pair_dot<T,true><<<n/(4*cols),threads>>>(base,src,x.data<float>(),out.data<float2>(),cols);
                else pair_dot<T,false><<<n/(4*cols),threads>>>(base,src,x.data<float>(),out.data<float2>(),cols);
            }
            check(cudaEventRecord(ev[1]));
            check(cudaEventSynchronize(ev[1]));
            float ms;
            check(cudaEventElapsedTime(&ms,ev[0],ev[1]));
            return ms*1000./repeat;
        };
        std::vector<double> us[2];
        for(int i=0;i<16;i++) {
            int which=(i^(i>>1))&1;
            double t=run(which);
            if(i<2)check(cudaMemcpy((i?b:a).data(),out.data(),8*n/cols,cudaMemcpyDeviceToHost));
            if(i>=4) us[which].push_back(t);
        }
        if(memcmp(a.data(),b.data(),8*n/cols)) throw std::runtime_error("dot mismatch");
        for(auto& r:us) std::sort(r.begin(),r.end());
        const auto median=[](const auto& t) { return (t[2]+t[3])/2; };
        const char* name=bulk ? "upload" : direct ? "mapped" : "device";
        std::cout<<name<<','<<n*sizeof(T)<<','<<e.bytes()<<','<<pack<<','
                 <<median(us[0])<<','<<median(us[1])<<'\n';
    }
    for(auto j:ev) check(cudaEventDestroy(j));
}

template<class T>
void sample(std::ifstream& in,size_t bytes,int cols) {
    if (!bytes || bytes>(512ull<<20) || bytes%sizeof(T) || cols<=0 || cols>65536)
        throw std::invalid_argument("expected a matrix up to 512 MiB, 1..65536 columns");
    std::vector<T> data(bytes/sizeof(T));
    in.read(reinterpret_cast<char*>(data.data()),bytes);
    bench(data,cols);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("ae_pagebench gguf SHARD TENSOR | bf16|fp32 RAW COLS | relay FP32 DEST_GPU");
    ae::require_cuda_host();
    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    const std::string type=argv[1];
    if (type=="relay") {
        relay(in,std::stoi(argv[3]));
        return 0;
    }
    std::cout<<"path,raw_bytes,packed_bytes,pack_ms,raw_us,packed_us\n";
    if (type=="gguf") {
        const auto model=ae::inspect(argv[2]);
        const auto& t=model.at(argv[3]);
        if (t.dims.size()!=2 || t.type!="BF16") throw std::invalid_argument("expected a BF16 matrix");
        in.seekg(t.offset);
        sample<unsigned short>(in,t.bytes,int(t.dims.front()));
    } else {
        const auto bytes=size_t(in.tellg());
        in.seekg(0);
        if (type=="bf16") sample<unsigned short>(in,bytes,std::stoi(argv[3]));
        else if (type=="fp32") sample<unsigned>(in,bytes,std::stoi(argv[3]));
        else throw std::invalid_argument("expected gguf, bf16 or fp32");
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
