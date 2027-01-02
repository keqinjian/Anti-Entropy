// Offline synthetic test/benchmark; no model download or default runtime change.
#include "backends/cpu_routed_experts.hpp"
#include "flash/quant.hpp"
#include "backends/cpu_features.hpp"
#include "core/resources.hpp"

#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace ae;
using namespace ae::cpu;
using Clock=std::chrono::steady_clock;
constexpr float sentinel=-99.25f;

void check(bool ok,const char* text) { if (!ok) throw std::runtime_error(text); }
void rejects(auto&& fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid routed request");
}
bool equal(std::span<const float> a,std::span<const float> b) {
    return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size_bytes())==0;
}
std::size_t positive(std::string_view s,std::size_t maximum) {
    std::size_t v=0;
    auto [p,ec]=std::from_chars(s.data(),s.data()+s.size(),v);
    if (ec!=std::errc{} || p!=s.data()+s.size() || !v || v>maximum)
        throw std::invalid_argument("invalid numeric option");
    return v;
}
struct Random {
    std::uint32_t seed=20270102;
    std::uint32_t next() {
        seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
        return seed;
    }
    float value() { return float(int(next()%65)-32)/256.f; }
};
struct MatrixBank {
    std::string_view encoding;
    std::size_t k,m,count,pitch;
    std::vector<std::uint8_t> weights;
    MatrixBank(std::string_view type,std::size_t cols,std::size_t channels,std::size_t n,Random& rng)
        :encoding(type),k(cols),m(channels),count(n),pitch(m*projection_row_bytes(type,k)),
         weights(n*pitch) {
        if (type=="F32") {
            for (std::size_t i=0;i<weights.size();i+=4) {
                const auto word=std::bit_cast<std::uint32_t>(rng.value());
                for (unsigned b=0;b<4;++b) weights[i+b]=std::uint8_t(word>>(8*b));
            }
            return;
        }
        for (auto& v:weights) v=std::uint8_t(rng.next());
        const auto* codec=std::find_if(std::begin(flash::quant::codecs),std::end(flash::quant::codecs),
            [&](const auto& c){return c.name==type;});
        check(codec!=std::end(flash::quant::codecs),"fixture codec");
        for (std::size_t i=0;i<weights.size();i+=codec->bytes) {
            const auto at=i+(type=="Q6_K"?208:0);
            // Finite small scales, with both signs, including zero.
            weights[at]=0;
            weights[at+1]=(i/codec->bytes)%17==0 ? 0 :
                std::uint8_t(0x18+((i/codec->bytes)%3==0 ? 0x80 : 0));
        }
    }
    ProjectionWeights matrix(std::size_t id) const {
        return {encoding,k,m,std::span(weights).subspan(id*pitch,pitch)};
    }
};
struct Fixture {
    std::size_t width,hidden,experts;
    MatrixBank gate,up,down,sgate,sup,sdown;
    std::vector<ExpertMatrices> bank;
    ExpertMatrices shared;
    Fixture(std::size_t k,std::size_t h,std::size_t n,std::string_view g,std::string_view d,std::string_view sh,Random& rng)
        :width(k),hidden(h),experts(n),gate(g,k,h,n,rng),up(g,k,h,n,rng),down(d,h,k,n,rng),
         sgate(sh,k,h,1,rng),sup(sh,k,h,1,rng),sdown(sh,h,k,1,rng),
         bank(n),shared{sgate.matrix(0),sup.matrix(0),sdown.matrix(0)} {
        for (std::size_t i=0;i<n;++i) bank[i]={gate.matrix(i),up.matrix(i),down.matrix(i)};
    }
    std::size_t bytes() const {
        return gate.weights.size()+up.weights.size()+down.weights.size()+
               sgate.weights.size()+sup.weights.size()+sdown.weights.size();
    }
};
struct Input {
    std::size_t rows,width,routes;
    std::vector<float> x,gains,shared_scores;
    std::vector<unsigned> ids;
    Input(const Fixture& f,std::size_t n,std::size_t k,std::string_view distribution,Random& rng)
        :rows(n),width(f.width),routes(k),x(n*width),gains(n*k),shared_scores(n),ids(n*k) {
        for (auto& v:x) v=rng.value();
        for (auto& v:shared_scores) v=rng.value();
        for (std::size_t r=0;r<rows;++r) for (std::size_t j=0;j<routes;++j) {
            const auto p=r*routes+j;
            std::size_t id;
            if (distribution=="concentrated") id=(j+r)%routes;
            else if (distribution=="skewed") id=j<routes/2 ? j :
                routes/2+(r*(routes-routes/2)+j-routes/2)%(f.experts-routes/2);
            else id=p;
            // Full 256 case: a permutation of all physical IDs. Small
            // shape fixture uses identity to avoid modulo collisions.
            ids[p]=unsigned(f.experts==256 ? (id*73+19)%256 : id%f.experts);
            gains[p]=float((j+1)*2)/float(routes*(routes+1));
        }
    }
    std::size_t active(std::size_t n) const {
        std::vector<bool> seen(n);
        for (auto id:ids) seen[id]=true;
        return std::count(seen.begin(),seen.end(),true);
    }
};
struct SerialScratch {
    std::vector<float> packed,gate,up,out,picks;
    std::vector<std::size_t> order;
    SerialScratch(std::size_t rows,std::size_t width,std::size_t hidden,std::size_t routes)
        :packed(rows*width),gate(rows*hidden),up(rows*hidden),out(rows*width),
         picks(rows*routes*width),order(rows) {}
    std::size_t bytes() const {
        return (packed.size()+gate.size()+up.size()+out.size()+picks.size())*sizeof(float)+order.size()*sizeof(std::size_t);
    }
};
struct ParallelScratch {
    std::vector<float> floats;
    std::vector<std::size_t> indices;
    explicit ParallelScratch(RoutedScratchSize s):floats(s.floats),indices(s.indices) {}
};
// Same physical-expert scan, three projection dispatches, activation and
// original rank merge as the trial's cpu_forward_detail::ffn. Router itself
// is outside the experiment (fixed identical routes, not model inference).
void serial(const Input& in,std::size_t hidden,std::size_t experts,SerialScratch& w,
            std::span<float> output,auto&& projection) {
    auto expert=[&](std::size_t id,std::size_t count,std::span<const float> x) {
        auto a=std::span(w.gate).first(count*hidden), b=std::span(w.up).first(count*hidden);
        projection(id,0,count,x,a);
        projection(id,1,count,x,b);
        for (std::size_t i=0;i<a.size();++i) a[i]=(a[i]*routed_detail::sigmoid(a[i]))*b[i];
        projection(id,2,count,a,std::span(w.out).first(count*in.width));
    };
    for (std::size_t id=0;id<experts;++id) {
        std::size_t count=0;
        for (std::size_t p=0;p<in.ids.size();++p) if (in.ids[p]==id) {
            w.order[count]=p;
            std::copy_n(in.x.data()+(p/in.routes)*in.width,in.width,w.packed.data()+count*in.width);
            ++count;
        }
        if (!count) continue;
        expert(id,count,std::span(w.packed).first(count*in.width));
        for (std::size_t j=0;j<count;++j)
            std::copy_n(w.out.data()+j*in.width,in.width,w.picks.data()+w.order[j]*in.width);
    }
    expert(experts,in.rows,in.x);
    for (std::size_t r=0;r<in.rows;++r) {
        const auto gain=routed_detail::sigmoid(in.shared_scores[r]);
        for (std::size_t j=0;j<in.width;++j) {
            float y=0;
            for (std::size_t rank=0;rank<in.routes;++rank) {
                const auto p=r*in.routes+rank;
                y=std::fma(w.picks[p*in.width+j],in.gains[p],y);
            }
            output[r*in.width+j]=std::fma(w.out[r*in.width+j],gain,y);
        }
    }
}
void baseline(const Fixture& f,const Input& in,SerialScratch& w,std::span<float> output,
              Workers& team,Crew crew={}) {
    serial(in,f.hidden,f.experts,w,output,[&](std::size_t id,unsigned p,std::size_t rows,
                                             std::span<const float> x,std::span<float> y) {
        const auto& weights=id==f.experts?f.shared:f.bank[id];
        project(p==0?weights.gate:p==1?weights.up:weights.down,rows,x,y,&team,crew);
    });
}
RoutedResult candidate(const Fixture& f,const Input& in,ParallelScratch& w,std::span<float> output,
                       Workers& team,Crew crew={},const std::function<bool()>& stop={}) {
    return routed_experts(f.bank,f.shared,in.rows,in.routes,in.x,in.ids,in.gains,in.shared_scores,
                          output,w.floats,w.indices,team,crew,stop);
}

void correctness(unsigned n) {
    constexpr auto max_jobs=std::numeric_limits<unsigned>::max();
    check(routed_detail::checked_jobs(max_jobs,1)==max_jobs,"single-worker job boundary");
    check(routed_detail::checked_jobs(1,max_jobs)==1,"single active job boundary");
    check(routed_detail::checked_jobs(max_jobs-4,4)==max_jobs-4,"parallel terminal claims boundary");
    rejects([&]{routed_detail::checked_jobs(max_jobs-3,4);});
    rejects([&]{routed_detail::checked_jobs(max_jobs,2);});
    rejects([&]{routed_detail::checked_jobs(1,0);});
    rejects([&]{routed_detail::checked_jobs(0,1);});
    rejects([&]{routed_detail::mul(std::numeric_limits<std::size_t>::max(),2);});
    Random rng;
    Workers team(n);
    std::size_t cases=0,values=0;
    struct Shape { std::size_t width,hidden; const char* gate; const char* down; };
    for (auto shape:{Shape{17,7,"F32","F32"},Shape{257,65,"F32","F32"},
                     Shape{256,256,"Q6_K","Q6_K"},Shape{256,256,"IQ3_XXS","IQ3_S"}}) {
        Fixture f(shape.width,shape.hidden,13,shape.gate,shape.down,shape.gate,rng);
        for (std::size_t rows:{1u,2u,3u,8u,32u}) for (auto pattern:{"concentrated","diffuse","skewed"}) {
            Input input(f,rows,3,pattern,rng);
            SerialScratch s(rows,f.width,f.hidden,input.routes);
            ParallelScratch p(routed_scratch(rows,input.routes,f.width,f.hidden));
            std::vector<float> ref(rows*f.width),out(ref.size(),sentinel);
            const Crew crew=n>1?Crew{1,n}:Crew{};
            baseline(f,input,s,ref,team,crew);
            check(candidate(f,input,p,out,team,crew)==RoutedResult::complete && equal(ref,out),"candidate differs");
            check(std::ranges::all_of(out,[](float v){return std::isfinite(v);}),"nonfinite fixture");
            for (int when:{1,2,3}) {
                std::fill(out.begin(),out.end(),sentinel);
                int polls=0;
                check(candidate(f,input,p,out,team,crew,[&]{return ++polls==when;})==RoutedResult::cancelled,
                      "cancel not observed");
                check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"cancel published output");
            }
            // Recovery after all three cancellations and callback exception.
            try {
                int polls=0;
                candidate(f,input,p,out,team,crew,[&]() -> bool {
                    if (++polls==2) throw std::runtime_error("callback");
                    return false;
                });
                throw std::logic_error("missing callback exception");
            } catch (const std::runtime_error& e) { check(std::string_view(e.what())=="callback","unexpected error"); }
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"failed callback published output");
            auto bad=input;
            bad.ids[1]=bad.ids[0];
            rejects([&]{candidate(f,bad,p,out,team,crew);});
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"invalid route wrote output");
            auto nonfinite=input;
            nonfinite.gains[0]=std::numeric_limits<float>::infinity();
            rejects([&]{candidate(f,nonfinite,p,out,team,crew);});
            nonfinite=input;
            nonfinite.shared_scores.back()=std::numeric_limits<float>::quiet_NaN();
            rejects([&]{candidate(f,nonfinite,p,out,team,crew);});
            rejects([&]{candidate(f,input,p,out,team,{n,n});});
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"invalid precision or crew wrote output");
            const auto old=f.bank[bad.ids[0]];
            f.bank[bad.ids[0]].down.channels++;
            rejects([&]{candidate(f,input,p,out,team,crew);});
            f.bank[bad.ids[0]]=old;
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"invalid weight wrote output");
            check(candidate(f,input,p,out,team,crew)==RoutedResult::complete && equal(ref,out),"recovery failed");
            if (shape.width==17 && rows==1 && std::string_view(pattern)=="concentrated") {
                const auto original=input.x;
                rejects([&]{candidate(f,input,p,input.x,team,crew);});
                check(equal(input.x,original),"input/output alias changed input");
                std::fill(p.floats.begin(),p.floats.end(),sentinel);
                rejects([&]{candidate(f,input,p,std::span(p.floats).subspan(1,out.size()),team,crew);});
                check(std::ranges::all_of(p.floats,[](float v){return v==sentinel;}),
                      "scratch/output alias changed scratch");
                std::copy(input.x.begin(),input.x.end(),p.floats.begin());
                const auto original_scratch=p.floats;
                rejects([&]{routed_experts(f.bank,f.shared,input.rows,input.routes,
                        std::span(p.floats).first(input.x.size()),input.ids,input.gains,input.shared_scores,
                        out,p.floats,p.indices,team,crew);});
                check(equal(p.floats,original_scratch) && equal(out,ref),
                      "scratch/input alias changed scratch or output");
            }
            // An insufficient caller grant does not allocate or enter the
            // candidate. The ordinary serial path remains independently usable.
            std::fill(out.begin(),out.end(),sentinel);
            check(routed_experts(f.bank,f.shared,input.rows,input.routes,input.x,input.ids,input.gains,
                  input.shared_scores,out,std::span(p.floats).first(1),p.indices,team,crew)
                  ==RoutedResult::insufficient_scratch,"short scratch not declined");
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"decline wrote output");
            check(routed_experts(f.bank,f.shared,input.rows,input.routes,input.x,input.ids,input.gains,
                  input.shared_scores,out,p.floats,std::span(p.indices).first(0),team,crew)
                  ==RoutedResult::insufficient_scratch,"short index map not declined");
            check(std::ranges::all_of(out,[](float v){return v==sentinel;}),"decline wrote output");
            baseline(f,input,s,out,team,crew);
            check(equal(ref,out),"fallback differs");
            ++cases; values+=out.size();
        }
    }
    std::cout<<"exact cases="<<cases<<" output_values="<<values<<"; cancellation and failure retirement passed\n";
}
void bench(unsigned n,std::string_view format,unsigned repeats,std::uint64_t ram_mib) {
    auto host=probe_limited({},n);
    check(n<=host.cores,"requested cores unavailable");
    constexpr std::size_t width=2048,hidden=512,experts=256,routes=8;
    const auto gate=format=="q6"?"Q6_K":format=="iq3"?"IQ3_XXS":"IQ3_S";
    const auto down=format=="q6"?"Q6_K":format=="iq3"?"IQ3_S":"IQ4_XS";
    const std::uint64_t payload=experts*(2*hidden*projection_row_bytes(gate,width)+width*projection_row_bytes(down,hidden))+
        2*hidden*projection_row_bytes("Q8_0",width)+width*projection_row_bytes("Q8_0",hidden);
    // Largest input/output, both benchmark workspaces, descriptor and
    // thread reserve, conservatively bounded before any allocation.
    const auto scratch=routed_scratch(32,routes,width,hidden).bytes();
    const auto reserve=(128+16ull*n)*MiB;
    require_budget("synthetic routed benchmark",payload+2*scratch+reserve,
                   std::min(ram_mib*MiB,host.free_ram));
    Random rng;
    Fixture fixture(width,hidden,experts,gate,down,"Q8_0",rng);
    Workers team(n);
    auto ms=[](auto&& fn) {
        auto start=Clock::now(); fn();
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    std::cerr<<"workers="<<n<<" packed_bytes="<<fixture.bytes()<<" AVX2="<<supports_avx2()
             <<" logical benchmark RAM grant="<<ram_mib*MiB<<"\n";
    std::cout<<std::setprecision(10)<<"format,rows,workers,distribution,active,phase,rep,first,baseline_ms,candidate_ms,ratio,baseline_scratch_bytes,candidate_scratch_bytes,exact\n";
    for (std::size_t rows:{1u,2u,8u,32u}) for (auto pattern:{"concentrated","diffuse"}) {
        Input input(fixture,rows,routes,pattern,rng);
        SerialScratch s(rows,width,hidden,routes);
        const auto need=routed_scratch(rows,routes,width,hidden);
        ParallelScratch p(need);
        std::vector<float> ref(rows*width),out(ref.size());
        auto baseline_run=[&]{baseline(fixture,input,s,ref,team);};
        auto candidate_run=[&]{check(candidate(fixture,input,p,out,team)==RoutedResult::complete,"candidate failed");};
        const auto first_a=ms(baseline_run),first_b=ms(candidate_run);
        check(equal(ref,out) && std::ranges::all_of(out,[](float v){return std::isfinite(v);}),"warm-up mismatch");
        const auto active=input.active(experts);
        auto report=[&](std::string_view phase,int rep,std::string_view order,double a,double b) {
            std::cout<<format<<','<<rows<<','<<n<<','<<pattern<<','<<active<<','<<phase
                <<','<<rep<<','<<order<<','<<a<<','<<b<<','<<a/b
                <<','<<s.bytes()<<','<<need.bytes()<<",true\n"<<std::flush;
        };
        // First invocation is separately labeled and always baseline-first.
        // The fixture is already initialized, so this is not a cold DRAM/SSD claim.
        report("initial_ordered",-1,"baseline",first_a,first_b);
        for(unsigned rep=0;rep<repeats;++rep) {
            double a,b;
            if (rep%2) {b=ms(candidate_run);a=ms(baseline_run);}
            else {a=ms(baseline_run);b=ms(candidate_run);}
            check(equal(ref,out),"timed output mismatch");
            report("paired",int(rep),rep%2?"candidate":"baseline",a,b);
        }
    }
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==3 && std::string_view(argv[1])=="--check") {
        correctness(unsigned(positive(argv[2],32)));
        return 0;
    }
    if (argc==6 && std::string_view(argv[1])=="--bench") {
        std::string_view format=argv[3];
        if (format!="q6" && format!="iq3" && format!="iq3s") throw std::invalid_argument("format q6|iq3|iq3s");
        bench(unsigned(positive(argv[2],32)),format,unsigned(positive(argv[4],20)),positive(argv[5],16384));
        return 0;
    }
    throw std::invalid_argument("usage: routed_experts_bench --check WORKERS | --bench CORES q6|iq3|iq3s REPEATS RAM_MIB");
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
