#include "codec/bunny_ops.hpp"
#include "codec/matvec.cuh"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

namespace ae::cuda::bunny {

// Several driver releases can advertise the same CUDA API version.
static std::string driver_revision() {
#ifdef _WIN32
    if (auto driver=GetModuleHandleW(L"nvcuda.dll")) {
        wchar_t path[1024];
        auto n=GetModuleFileNameW(driver,path,1024);
        std::error_code error;
        if (n && n<1024) {
            auto stamp=std::filesystem::last_write_time(path,error);
            if (!error) return std::to_string(stamp.time_since_epoch().count());
        }
    }
#else
    std::string version;
    if (std::ifstream("/sys/module/nvidia/version")>>version) return version;
#endif
    return "unknown";
}

std::string binding(int device) {
    cudaDeviceProp props{};
    int driver=0;
    if (cudaGetDeviceProperties(&props,device)!=cudaSuccess ||
        cudaDriverGetVersion(&driver)!=cudaSuccess) return {};
    std::string uuid;
    for (unsigned char byte:props.uuid.bytes) {
        constexpr char hex[]="0123456789abcdef";
        uuid+=hex[byte>>4];
        uuid+=hex[byte&15];
    }
    static const auto revision=driver_revision();
    return "bunny-ops-v1/sm"+std::to_string(10*props.major+props.minor)+"/"+uuid+"/"+
           std::to_string(driver)+"-"+revision+"/"+std::to_string(CUDART_VERSION)+"/"+
           std::to_string(hc_local())+"/"+AE_BUNNY_BUILD;
}

namespace {
struct Choice {
    int m,n;
    bool retained,graph;
    std::size_t scratch;
    int candidate;
};

struct Table {
    std::string key;
    std::vector<Choice> choices;
    IQGains iq;
    bool trace=false;
};

Table parse_table(std::istream& in) {
    Table table;
    unsigned count=0;
    if (!(in>>table.key>>count) || count>64) return {};
    for (unsigned i=0;i<count;++i) {
        std::string op;
        Choice c{};
        if (!(in>>op>>c.m>>c.n>>c.retained>>c.graph>>c.scratch>>c.candidate)) return {};
        if (op=="iq-prefill-gate-v1") {
            if (c.m!=512 || c.n!=2048 || c.graph || c.retained || c.scratch!=96*1024*1024 || c.candidate<0)
                return {};
            table.iq.prefill_gate=c.candidate;
            continue;
        }
        if (op.starts_with("iq-") && c.n==1024) {
            if (c.graph || c.retained || c.scratch!=96*1024*1024 || c.candidate<0) return {};
            if (op=="iq-win5-v1" && c.m==12288) table.iq.win5=c.candidate;
            else if (op=="iq-win6-v1" && c.m==2048) table.iq.win6=c.candidate;
            else if (op=="iq-half5-v1" && c.m==12288) table.iq.half5=c.candidate;
            else if (op=="iq-half6-v1" && c.m==2048) table.iq.half6=c.candidate;
            else return {};
            continue;
        }
        if (op.starts_with("iq-")) {
            const struct { const char* name; int rows; LayoutGain* gain; } fields[]={
                {"iq-gate-v1",512,&table.iq.gate},{"iq-down-v1",2048,&table.iq.down},
                {"iq-q5-v1",12288,&table.iq.q5},{"iq-q6-v1",2048,&table.iq.q6},
                {"iq-q4-v1",2048,&table.iq.q4},{"iq-iq4-v1",2048,&table.iq.iq4}};
            LayoutGain* gain=nullptr;
            for (auto [name,rows,slot]:fields) if (op==name && c.m==rows) gain=slot;
            if (!gain || (c.n!=2 && c.n!=3) || c.retained || !c.graph || c.scratch || c.candidate<0) return {};
            (c.n==2 ? gain->two : gain->three)=c.candidate;
            continue;
        } else if (op=="hc-packed4-f32-v1") {
            if (c.m!=260 || (c.n!=2 && c.n!=3) || c.retained || c.scratch ||
                c.candidate<hc_candidate::shared || c.candidate>hc_candidate::local ||
                (c.candidate==hc_candidate::local && !hc_local())) return {};
        } else if (op=="hc-panel-f32-v1") {
            if (c.m!=260 || (c.n!=2 && c.n!=3) || !c.retained || !c.graph || c.scratch || c.candidate) return {};
        } else if (op=="verify-input-f32-v1") {
            if ((c.m!=8192 && c.m!=12288) || (c.n!=2 && c.n!=3) || c.retained || !c.graph || c.scratch ||
                c.candidate<0 || c.candidate>(c.n==2 ? 2 : 1)) return {};
        } else if (op=="q8x4-digits3-v1") {
            if ((c.m!=8192 && c.m!=12288) || c.n<1024 || c.n>4096 ||
                c.candidate<1 || c.candidate>5 || (c.candidate==1 && c.n%64)) return {};
        } else return {};
        table.choices.push_back(c);
    }
    if (!(in>>std::ws).eof()) return {};
    return table;
}

Table read_table() {
#ifdef _WIN32
    const auto* path=_wgetenv(L"AE_BUNNY_OPS");
#else
    const auto* path=std::getenv("AE_BUNNY_OPS");
#endif
    if (!path || !*path) return {};
    std::ifstream in{std::filesystem::path(path),std::ios::ate};
    Table table;
    if (in && in.tellg()<=16384) table=parse_table(in.seekg(0));
    table.trace=std::getenv("AE_BUNNY_TRACE")!=nullptr;
    if (table.trace && table.key.empty())
        std::fputs("ae.bunny status=rejected fallback=heuristic\n",stderr);
    return table;
}

const Table* current(int device=-1) {
    static const Table table=read_table();
    if (table.key.empty()) return nullptr;
    if (device<0 && cudaGetDevice(&device)!=cudaSuccess) return nullptr;
    thread_local int previous=-1;
    thread_local bool match=false;
    if (device!=previous) {
        previous=device;
        match=table.key==binding(device);
        if (table.trace) std::fprintf(stderr,"ae.bunny device=%d status=%s\n",device,match?"loaded":"stale");
    }
    return match ? &table : nullptr;
}

int select(int m,int n,bool retained,std::size_t scratch,cudaStream_t stream) {
    const auto* table=current();
    if (!table) return -1;
    cudaStreamCaptureStatus status{};
    if (stream && cudaStreamIsCapturing(stream,&status)!=cudaSuccess) return -1;
    const bool graph=status==cudaStreamCaptureStatusActive;
    for (const auto& c:table->choices) {
        if (c.m!=m || c.retained!=retained || c.scratch!=scratch || c.graph!=graph) continue;
        if (m!=260 && c.n<1024) continue; // Short input projections have a separate plan.
        // Separate exact verification shapes and partial tiles on either side of 2K.
        if (m==260 ? n!=c.n : ((n<=2048)!=(c.n<=2048) || (n%64==0)!=(c.n%64==0))) continue;
        if (table->trace)
            std::fprintf(stderr,"ae.bunny hit op=%s n=%d m=%d retained=%d graph=%d candidate=%d\n",
                         m==260?"hc":"q8",n,m,int(retained),int(graph),c.candidate);
        return c.candidate;
    }
    return -1;
}
}

void load() { current(); }

IQGains iq_gains(int device) {
    if (const auto* table=current(device)) return table->iq;
    return {};
}

int hc(int n,cudaStream_t stream) {
    return select(260,n,false,0,stream);
}

int verify_input(int m,int n) {
    if (const auto* table=current())
        for (const auto& c:table->choices)
            if (c.m==m && c.n==n) return c.candidate;
    return -1;
}

unsigned hc_panel_rows(int device) {
    unsigned rows=0;
    if (const auto* table=current(device))
        for (const auto& c:table->choices)
            if (c.m==260 && c.retained) rows|=1u<<c.n;
    return rows;
}

int q8(int m,int n,bool retained,std::size_t scratch,cudaStream_t stream) {
    if (n<1024 || n>4096) return -1;
    return select(m,n,retained,scratch,stream);
}

} // namespace ae::cuda::bunny
