// Explicit, local Qwen4 mapped split comparison. No profile publication.
#include "bunny_split.hpp"
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>

namespace {
using namespace ae;
using namespace ae::bunny;
using Clock=std::chrono::steady_clock;
using Path=std::filesystem::path;

struct Options {
    Limits limits;
    qwen::Request request;
    std::vector<unsigned> inputs;
    unsigned uses=0,budget=0;
    std::vector<Path> pilot;
};

Options parse(int argc,auto argv) {
    if (argc<2) throw std::invalid_argument(
        "ae_bunny_split WEIGHTS --gpu ID --vram-mib N --gpu ID --vram-mib N --ram-mib N "
        "--pinned-mib N --input N [--input N ...] --context N --window N --max-tokens N --codec-policy mapped "
        "[--reserve-mib N --cores N --sgemm --mtp N --projection-cache-mib N] "
        "[--pilot SHORT --pilot LONG --uses N --budget-ms N]");
    Options o;
    auto& r=o.request;
    auto& l=o.limits;
    for (int i=2;i<argc;++i) {
        const auto k=Path(argv[i]).string();
        if (k=="--sgemm") { r.sgemm=true; continue; }
        if (++i==argc) throw std::invalid_argument("missing value for "+k);
        if (k=="--pilot") { o.pilot.emplace_back(argv[i]); continue; }
        const auto v=Path(argv[i]).string();
        if (k=="--codec-policy") { r.codec_policy=parse_codec_policy(v); continue; }
        unsigned n;
        auto [end,error]=std::from_chars(v.data(),v.data()+v.size(),n);
        if (error!=std::errc{} || end!=v.data()+v.size()) throw std::invalid_argument("invalid "+k);
        if (k=="--gpu" && n<=INT_MAX) l.gpus.push_back(int(n));
        else if (k=="--vram-mib") l.caps.push_back(n*MiB);
        else if (k=="--ram-mib") l.ram=n*MiB;
        else if (k=="--pinned-mib") l.pinned=n*MiB;
        else if (k=="--reserve-mib") l.reserve=n*MiB;
        else if (k=="--cores") l.cores=n;
        else if (k=="--input") o.inputs.push_back(n);
        else if (k=="--context") r.context=n;
        else if (k=="--window") r.window=n;
        else if (k=="--max-tokens") r.max_tokens=n;
        else if (k=="--mtp") r.mtp=n;
        else if (k=="--projection-cache-mib") r.projection_cache=n*MiB;
        else if (k=="--uses") o.uses=n;
        else if (k=="--budget-ms") o.budget=n;
        else throw std::invalid_argument("unknown option "+k);
    }
    if (l.gpus.size()!=2 || l.gpus.front()==l.gpus.back() || l.caps.size()!=2 ||
        r.codec_policy!=CodecPolicy::mapped || o.inputs.empty() || std::ranges::min(o.inputs)<r.window)
        throw std::invalid_argument("need two distinct capped GPUs, mapped weights and one full prompt window");
    if ((!o.pilot.empty() || o.uses || o.budget) && (o.pilot.size()!=2 || !o.uses || !o.budget))
        throw std::invalid_argument("supply two --pilot paths in increasing length, --uses and --budget-ms");
    qwen::check_context(std::ranges::max(o.inputs),r.max_tokens,r.context);
    return o;
}

std::string read(const Path& path) {
    std::ifstream file(path,std::ios::binary);
    const auto bytes=std::filesystem::file_size(path);
    if (!file || !bytes || bytes>16*MiB)
        throw std::invalid_argument("supply a nonempty prompt of at most 16 MiB");
    std::string s(std::istreambuf_iterator<char>{file},{});
    if (s.starts_with("\xef\xbb\xbf")) s.erase(0,3);
    return s;
}

Decision compare(const Options& o,const Model& model,const std::vector<Candidate>& plans,
                 const auto& elapsed,double& extra) {
    if (plans.size()!=2) return {"no distinct eligible candidate"};
    if (o.pilot.empty()) return {"plan only"};
    if (o.uses==1) return {"one request cannot repay two pilot runs"};
    const std::array prompts{read(o.pilot[0]),read(o.pilot[1])};
    if (prompts[0]==prompts[1]) return {"identical pilot requests"};
    std::array<std::vector<int>,2> expected;
    Pair points[2];
    double load[2];
    auto r=o.request;
    qwen::Callbacks cb;
    cb.cancelled=[&] { return elapsed()>=o.budget; };
    for (unsigned arm:{0,1}) {
        const auto& p=plans[arm];
        r.split=p.split;
        bool admitted=false;
        cb.on_plan=[&](const qwen::Plan& current) {
            const auto& s=current.stages.front();
            admitted=s.device==p.head && s.end==p.cut && current.slots==p.slots &&
                     current.pinned_peak==p.pinned;
        };
        if (cb.cancelled()) return {"budget exhausted"};
        const auto begin=elapsed();
        qwen::Runtime runtime(model,probe(o.limits.gpus),o.limits,r,cb);
        if (!admitted) return {"placement changed during admission"};
        load[arm]=elapsed()-begin;
        for (unsigned i:{0,1}) {
            r.prompt=prompts[i];
            auto result=runtime.run(r,cb);
            if (cb.cancelled() || result.reason=="cancelled") return {"budget exhausted"};
            const auto& warm=result.decode_warmup;
            const auto steps=result.generated.empty()?0u:unsigned(result.generated.size()-1);
            const bool same=!arm || result.generated==expected[i];
            std::cerr<<"{\"split\":"<<r.split<<",\"pilot\":"<<i<<",\"load_ms\":"<<load[arm]
                     <<",\"input\":"<<result.prompt_tokens<<",\"decode_steps\":"<<steps
                     <<",\"stop\":"<<quote(result.reason)<<",\"same_tokens\":"<<(same?"true":"false")
                     <<",\"first_ms\":"<<result.first_ms<<",\"decode_ms\":"<<result.decode_ms
                     <<",\"warm_steps\":"<<warm.steps<<",\"warm_ms\":"<<warm.ms<<"}\n";
            if (result.reason!="stop" || result.cached_tokens || !steps) return {"incomplete or cached pilot"};
            if (!arm) expected[i]=std::move(result.generated);
            else if (!same) return {"output changed"};
            if (!warm.steps || warm.steps>=steps) return {"missing steady decode"};
            points[arm][i]={result.prompt_tokens,steps,warm.steps,result.first_ms,result.decode_ms,warm.ms};
        }
        const auto& samples=points[arm];
        if (samples[0].input>=samples[1].input || samples[0].input>std::ranges::min(o.inputs) ||
            samples[1].input<std::ranges::max(o.inputs))
            return {"input outside calibration"};
        // A one-token response can save at most its original first token latency.
        if (!arm) for (auto n:o.inputs)
            if (o.uses*first(samples,n)<=elapsed()) return {"cannot recover first load"};
    }
    if (cb.cancelled()) return {"budget exhausted"};
    extra=std::max(0.,load[1]-load[0]);
    const auto once=elapsed()+extra;
    Decision worst{};
    for (auto n:o.inputs) {
        auto d=price(points[0],points[1],n,r.max_tokens,once,o.uses);
        std::cerr<<"{\"forecast_input\":"<<n<<",\"saving_ms\":"<<d.saving_ms
                 <<",\"reason\":"<<quote(d.reason)<<",\"break_even_requests\":";
        if (d.break_even) std::cerr<<d.break_even; else std::cerr<<"null";
        std::cerr<<"}\n";
        worst=combine(worst,d);
    }
    return worst;
}
} // namespace

#ifdef _WIN32
int wmain(int argc,wchar_t** argv) try {
#else
int main(int argc,char** argv) try {
#endif
    const auto start=Clock::now();
    auto ms=[&] { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); };
    const auto o=parse(argc,argv);
    limit_cores(o.limits.cores);
    const Path path(argv[1]);
    const auto model=read_model({&path,1});
    const auto plans=shortlist(model,probe(o.limits.gpus),o.limits,o.request,std::ranges::max(o.inputs));
    for (auto& p:plans)
        std::cerr<<"{\"split\":"<<p.split<<",\"head\":"<<p.head<<",\"cut\":"<<p.cut
                 <<",\"slots\":"<<p.slots<<",\"pinned_peak\":"<<p.pinned<<"}\n";
    const double plan_ms=ms();
    double extra=0;
    Decision d{"budget exhausted"};
    try { d=compare(o,model,plans,ms,extra); }
    catch (const qwen::Weights::Cancelled&) {}
    std::cout<<"{\"activated\":false,\"reason\":"<<quote(d.reason)
             <<",\"proposed_split\":"<<(d.proposed?plans.back().split:0)
             <<",\"plan_ms\":"<<plan_ms<<",\"calibration_ms\":"<<ms()<<",\"extra_load_ms\":"<<extra
             <<",\"uses\":"<<o.uses<<",\"output_limit\":"<<o.request.max_tokens
             <<",\"break_even_requests\":";
    if (d.break_even) std::cout<<d.break_even; else std::cout<<"null";
    std::cout<<"}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
