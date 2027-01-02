#include "backends/cpu_qwen_qsa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace ae::cpu;
using F=std::vector<float>;
using D=std::vector<double>;
constexpr auto qwidth=qwen_qsa_query,kwidth=qwen_qsa_kv,owidth=qwen_qsa_output;
constexpr auto iwidth=qsa_index_width,iqwidth=4*iwidth;
constexpr float poison=std::numeric_limits<float>::quiet_NaN();

void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}

float sample(std::size_t i,unsigned salt) {
    return float(int((i*43+salt*19+(i/17)*11)%103)-51)/52;
}

struct Weights {
    F q=F(256),k=F(256),iq=F(128,1.f),ik=F(128,1.f);
    explicit Weights(bool indexed=true) {
        for (std::size_t j=0;j<256;++j) { q[j]=1+sample(j,1)/4; k[j]=1+sample(j,2)/4; }
        if (indexed) for (std::size_t j=0;j<128;++j) {
            iq[j]=1+sample(j,6)/4;
            ik[j]=1+sample(j,7)/4;
        } else { iq.clear(); ik.clear(); }
    }
    QwenQsaWeights view() const { return {q,k,iq,ik}; }
};

struct Input {
    F q,k,v,iq,ik;
    bool indexed;
    Input(std::size_t start,std::size_t n,bool index=true,bool ranked=true):
        q(n*qwidth),k(n*kwidth),v(n*kwidth),
        iq(index?n*iqwidth:0),ik(index?n*iwidth:0),indexed(index) {
        for (std::size_t r=0;r<n;++r) {
            const auto p=start+r;
            for (std::size_t j=0;j<qwidth;++j) q[r*qwidth+j]=sample(p*qwidth+j,3);
            for (std::size_t j=0;j<kwidth;++j) {
                k[r*kwidth+j]=sample(p*kwidth+j,4);
                v[r*kwidth+j]=sample(p*kwidth+j,5);
            }
            if (index) {
                // Nonrotated index channels give a deliberate ranking:
                // group 0 has score zero, all other groups tie positively.
                // The first sparse row therefore omits group 0 and includes
                // new group 512. Later ties favor earlier logical groups.
                if (ranked) {
                    for (unsigned h=0;h<4;++h) iq[r*iqwidth+h*iwidth+70]=1;
                    ik[r*iwidth+70]=p/4==0?-1.f:1.f;
                } else {
                    for (std::size_t j=0;j<iqwidth;++j) iq[r*iqwidth+j]=sample(p*iqwidth+j,8);
                    for (std::size_t j=0;j<iwidth;++j) ik[r*iwidth+j]=sample(p*iwidth+j,9);
                }
            }
        }
    }
    QwenQsaInput view(std::size_t start,std::size_t n) const {
        return {std::span(q).subspan(start*qwidth,n*qwidth),
                std::span(k).subspan(start*kwidth,n*kwidth),
                std::span(v).subspan(start*kwidth,n*kwidth),
                indexed?std::span(iq).subspan(start*iqwidth,n*iqwidth):std::span<const float>{},
                indexed?std::span(ik).subspan(start*iwidth,n*iwidth):std::span<const float>{}};
    }
};

struct Storage {
    F k,v,pools,tail;
    QwenQsaState state;
    F query,shadow,scores;
    std::vector<std::size_t> slots;
    std::vector<int> ids;
    std::vector<QsaHostCandidate> candidates;
    Storage(std::size_t cap,bool index=true,GqaHostMode mode=GqaHostMode::scalar,unsigned crew=1):
        k(cap*kwidth,poison),v(cap*kwidth,poison),pools(index?cap/4*iwidth:0,poison),
        tail(index?3*iwidth:0,poison),state{k,v,{pools,tail},0},
        query(qwidth,poison),shadow(index?3*iwidth:0,poison),scores(mode==GqaHostMode::scalar?std::min(cap,qwen_qsa_max_visible):
            gqa_host_scratch_floats(qwen_qsa_shape,mode,std::min(cap,qwen_qsa_max_visible),crew),poison),
        slots(std::min(cap,qwen_qsa_max_visible)),ids(cap>=2052?512:0),candidates(ids.size()) {}
    QwenQsaScratch scratch() { return {query,shadow,ids,candidates,{slots,scores}}; }
};

// Independent double normalization/rotation. Absolute position, no ring or
// shared production helpers; angle and softmax math evaluated in double.
D norm(std::span<const float> raw,std::span<const float> weights,std::size_t pos) {
    D result(raw.begin(),raw.end());
    double ss=0;
    for (double x:result) ss+=x*x;
    const double scale=std::sqrt(ss/result.size()+1e-6);
    for (std::size_t j=0;j<result.size();++j) result[j]=result[j]/scale*weights[j];
    for (unsigned d=0;d<32;++d) {
        const double a=result[d],b=result[d+32],theta=pos/std::pow(1e7,double(d)/32);
        result[d]=a*std::cos(theta)-b*std::sin(theta);
        result[d+32]=a*std::sin(theta)+b*std::cos(theta);
    }
    return result;
}

struct Oracle {
    const Weights& w;
    std::size_t capacity;
    D k,v,pools;
    F index_raw;
    Oracle(const Weights& weights,std::size_t cap):w(weights),capacity(cap),
        k(cap*kwidth),v(cap*kwidth),pools(cap/4*iwidth),index_raw(cap*iwidth) {}

    void append(const Input& in,std::size_t row,std::size_t pos) {
        for (std::size_t h=0;h<2;++h) {
            const auto offset=row*kwidth+h*256;
            auto kn=norm(std::span(in.k).subspan(offset,256),w.k,pos);
            std::copy(kn.begin(),kn.end(),k.begin()+pos*kwidth+h*256);
        }
        std::copy_n(in.v.begin()+row*kwidth,kwidth,v.begin()+pos*kwidth);
        if (!in.indexed) return;
        std::copy_n(in.ik.begin()+row*iwidth,iwidth,index_raw.begin()+pos*iwidth);
        if (pos%4==3) {
            F pooled(iwidth);
            for (std::size_t j=0;j<iwidth;++j) {
                double sum=0;
                for (std::size_t t=pos-3;t<=pos;++t) sum+=index_raw[t*iwidth+j];
                pooled[j]=float(sum/4);
            }
            auto pn=norm(pooled,w.ik,pos-3);
            std::copy(pn.begin(),pn.end(),pools.begin()+pos/4*iwidth);
        }
    }

    std::vector<std::size_t> tokens(const Input& in,std::size_t row,std::size_t pos) {
        std::vector<std::size_t> result;
        const auto complete=(pos+1)/4;
        if (complete<=512) {
            for (std::size_t t=0;t<=pos;++t) result.push_back(t);
            return result;
        }
        std::array<D,4> q;
        for (unsigned h=0;h<4;++h)
            q[h]=norm(std::span(in.iq).subspan(row*iqwidth+h*iwidth,iwidth),w.iq,pos);
        struct Score { double value; std::size_t id; };
        std::vector<Score> ranked;
        for (std::size_t g=0;g<complete;++g) {
            double score=0;
            for (const auto& head:q) {
                double dot=0;
                for (std::size_t d=0;d<iwidth;++d) dot+=head[d]*pools[g*iwidth+d];
                score+=std::max(dot,0.)/std::sqrt(128.);
            }
            ranked.push_back({score,g});
        }
        std::sort(ranked.begin(),ranked.end(),[](Score a,Score b) {
            return a.value>b.value || (a.value==b.value && a.id<b.id);
        });
        ranked.resize(512);
        std::sort(ranked.begin(),ranked.end(),[](Score a,Score b) {return a.id<b.id;});
        for (auto g:ranked) for (unsigned j=0;j<4;++j) result.push_back(g.id*4+j);
        for (std::size_t t=complete*4;t<=pos;++t) result.push_back(t);
        check(result.front()==4,"first low-scoring group should be excluded");
        return result;
    }

    D attention(const Input& in,std::size_t row,std::size_t pos) {
        auto visible=tokens(in,row,pos);
        D out(owidth),scores(visible.size());
        for (std::size_t h=0;h<16;++h) {
            const auto offset=row*qwidth+h*512;
            auto q=norm(std::span(in.q).subspan(offset,256),w.q,pos);
            for (std::size_t t=0;t<visible.size();++t) {
                double dot=0;
                for (std::size_t j=0;j<256;++j) dot+=q[j]*k[visible[t]*kwidth+h/8*256+j];
                scores[t]=dot/16.;
            }
            const auto peak=*std::max_element(scores.begin(),scores.end());
            double denominator=0;
            for (auto& x:scores) { x=std::exp(x-peak); denominator+=x; }
            for (std::size_t j=0;j<256;++j) {
                double value=0;
                for (std::size_t t=0;t<visible.size();++t)
                    value+=scores[t]*v[visible[t]*kwidth+h/8*256+j];
                out[h*256+j]=value/denominator/(1+std::exp(-double(in.q[offset+256+j])));
            }
        }
        return out;
    }

    // Long-prefix test seeds a physically committed prefix independently:
    // evaluate historical preparation only, not O(prefix^2) attention.
    void seed(Storage& state,std::size_t n,bool ranked=true) {
        for (std::size_t row=0;row<n;++row) {
            Input prefix(row,1,!w.ik.empty(),ranked);
            append(prefix,0,row);
        }
        std::copy_n(k.begin(),n*kwidth,state.k.begin());
        std::copy_n(v.begin(),n*kwidth,state.v.begin());
        if (!w.ik.empty()) {
            std::copy_n(pools.begin(),n/4*iwidth,state.pools.begin());
            std::copy_n(index_raw.begin()+n/4*4*iwidth,n%4*iwidth,state.tail.begin());
        }
        state.state.position=n;
    }
};

double worst_attention=0,worst_key=0,worst_index=0;
void near(double expected,float actual,double tolerance,double& worst) {
    const auto error=std::abs(expected-actual);
    worst=std::max(worst,error);
    if (!(error<=tolerance)) {
        std::cerr << "expected=" << expected << " actual=" << actual << " error=" << error << '\n';
        throw std::runtime_error("Qwen QSA reference mismatch");
    }
}

void equivalent(std::span<const float> a,std::span<const float> b,const char* message) {
    check(a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin()),message);
}

void scenario(std::size_t start,std::size_t n,bool indexed,bool ranked=true,
              GqaHostMode mode=GqaHostMode::scalar,ae::Workers* workers=nullptr,ae::Crew crew={}) {
    const auto cap=start+n+3; // Uncommitted suffix remains poisoned.
    Weights w(indexed);
    Input in(start,n,indexed,ranked);
    Storage batch(cap,indexed),split(cap,indexed,mode,workers?crew.end-crew.begin:1);
    Oracle oracle(w,cap),second(w,cap);
    oracle.seed(batch,start,ranked);
    second.seed(split,start,ranked);
    F out(n*owidth),chunked(n*owidth);
    qwen_qsa(batch.state,in.view(0,n),w.view(),out,batch.scratch());
    for (std::size_t i=0;i<n;) {
        const auto count=std::min(n-i,i%3+1);
        auto scratch=split.scratch();
        scratch.mode=mode; scratch.workers=workers; scratch.crew=crew;
        qwen_qsa(split.state,in.view(i,count),w.view(),
                  std::span(chunked).subspan(i*owidth,count*owidth),scratch);
        i+=count;
    }
    check(batch.state.position==start+n && split.state.position==start+n,"cursor");
    equivalent(out,chunked,"split output mismatch");
    check(std::memcmp(out.data(),chunked.data(),out.size()*sizeof(float))==0,"split bitwise output mismatch");
    equivalent(std::span(batch.k).first((start+n)*kwidth),std::span(split.k).first((start+n)*kwidth),"split K mismatch");
    equivalent(std::span(batch.v).first((start+n)*kwidth),std::span(split.v).first((start+n)*kwidth),"split V mismatch");
    if (indexed) {
        equivalent(std::span(batch.pools).first((start+n)/4*iwidth),
                   std::span(split.pools).first((start+n)/4*iwidth),"split pool mismatch");
        equivalent(std::span(batch.tail).first((start+n)%4*iwidth),
                   std::span(split.tail).first((start+n)%4*iwidth),"split tail mismatch");
    }
    for (std::size_t i=0;i<n;++i) {
        oracle.append(in,i,start+i);
        auto expected=oracle.attention(in,i,start+i);
        for (std::size_t j=0;j<owidth;++j) near(expected[j],out[i*owidth+j],2e-4,worst_attention);
        for (std::size_t j=0;j<kwidth;++j) {
            near(oracle.k[(start+i)*kwidth+j],batch.k[(start+i)*kwidth+j],4e-4,worst_key);
            check(oracle.v[(start+i)*kwidth+j]==batch.v[(start+i)*kwidth+j],"value altered");
        }
    }
    if (indexed) {
        for (std::size_t i=0;i<(start+n)/4*iwidth;++i) near(oracle.pools[i],batch.pools[i],2e-5,worst_index);
        for (std::size_t i=0;i<(start+n)%4*iwidth;++i)
            check(oracle.index_raw[(start+n)/4*4*iwidth+i]==batch.tail[i],"live tail");
    }
    check(std::isnan(batch.k[(start+n)*kwidth]) && std::isnan(batch.v[(start+n)*kwidth]),"future KV modified");
    if (indexed && (start+n)/4<cap/4)
        check(std::isnan(batch.pools[(start+n)/4*iwidth]),"future pool modified");
    if ((start+n)/4>512) {
        // Explicitly verify the selected groups, not only attention output.
        for (std::size_t i=0;i<512;++i)
            check(batch.ids[i]==int(i+1) && split.ids[i]==int(i+1),"sparse rank/tie mismatch");
    }

    // Reset does not need to clear any old state: compare a fresh one-row
    // append with old contents still physically present.
    batch.state.position=0;
    Storage fresh(cap,indexed);
    Input first(0,1,indexed);
    F actual(owidth),expected(owidth);
    qwen_qsa(batch.state,first.view(0,1),w.view(),actual,batch.scratch());
    qwen_qsa(fresh.state,first.view(0,1),w.view(),expected,fresh.scratch());
    equivalent(actual,expected,"reset exposed stale history");
}

void rejected(GqaHostMode mode=GqaHostMode::scalar) {
    constexpr std::size_t start=7,n=3,cap=start+n;
    Weights w;
    Input good(start,n);
    ae::Workers workers(2);
    Storage state(cap,true,mode,workers.size()),reference(cap);
    auto make_scratch=[&]{
        auto scratch=state.scratch();
        scratch.mode=mode; scratch.workers=&workers;
        return scratch;
    };
    Oracle oracle(w,cap),other(w,cap);
    oracle.seed(state,start);
    other.seed(reference,start);
    const F old_k(state.k.begin(),state.k.begin()+start*kwidth);
    const F old_v(state.v.begin(),state.v.begin()+start*kwidth);
    const F old_p(state.pools.begin(),state.pools.begin()+start/4*iwidth);
    const F old_tail(state.tail);
    F out(n*owidth,42);
    auto preserve=[&] {
        check(state.state.position==start,"failed append advanced cursor");
        equivalent(old_k,std::span(state.k).first(old_k.size()),"committed K changed");
        equivalent(old_v,std::span(state.v).first(old_v.size()),"committed V changed");
        equivalent(old_p,std::span(state.pools).first(old_p.size()),"committed pools changed");
        equivalent(old_tail,state.tail,"committed tail changed");
    };
    auto reject=[&](QwenQsaInput in,QwenQsaWeights weights,std::span<float> output,QwenQsaScratch scratch) {
        try { qwen_qsa(state.state,in,weights,output,scratch); }
        catch (const std::invalid_argument&) { preserve(); return; }
        throw std::runtime_error("malformed Qwen QSA accepted");
    };
    auto bad=good.view(0,n);
    bad.value=bad.value.first(bad.value.size()-1);
    reject(bad,w.view(),out,make_scratch());
    auto norm=w.view();
    norm.key_norm={};
    reject(good.view(0,n),norm,out,make_scratch());
    reject(good.view(0,n),w.view(),std::span(out).first(out.size()-1),make_scratch());
    auto scratch=make_scratch();
    scratch.attention.scores=scratch.attention.scores.first(scratch.attention.scores.size()-1);
    reject(good.view(0,n),w.view(),out,scratch);
    if (mode!=GqaHostMode::scalar) {
        scratch=make_scratch(); scratch.workers=nullptr;
        reject(good.view(0,n),w.view(),out,scratch);
        scratch=make_scratch(); scratch.crew={1,3};
        reject(good.view(0,n),w.view(),out,scratch);
    }
    scratch=make_scratch();
    scratch.attention.scores=std::span(state.k).first(scratch.attention.scores.size());
    reject(good.view(0,n),w.view(),out,scratch);
    bad=good.view(0,n);
    bad.index_key=std::span(state.tail).first(n*iwidth); // state and input alias
    reject(bad,w.view(),out,make_scratch());
    Input too_many(start,n+1);
    F oversized((n+1)*owidth);
    reject(too_many.view(0,n+1),w.view(),oversized,make_scratch());
    check(out.front()==42 && std::isnan(state.k[start*kwidth]),"validation wrote output or bank");

    // Failure after appending completed group + new tail must not damage
    // committed prefix. Replaying after the failure gives identical states.
    auto bad_data=good;
    bad_data.q[2*qwidth]=poison;
    bool failed=false;
    try { qwen_qsa(state.state,bad_data.view(0,n),w.view(),out,make_scratch()); }
    catch (const std::runtime_error&) { failed=true; preserve(); }
    check(failed && !std::isnan(state.k[start*kwidth]),"late failure not exercised");
    F expected(n*owidth);
    qwen_qsa(state.state,good.view(0,n),w.view(),out,make_scratch());
    qwen_qsa(reference.state,good.view(0,n),w.view(),expected,reference.scratch());
    equivalent(out,expected,"replay output");
    equivalent(state.k,reference.k,"replay keys");
    equivalent(state.v,reference.v,"replay values");
    equivalent(state.pools,reference.pools,"replay pools");
    equivalent(std::span(state.tail).first((start+n)%4*iwidth),
               std::span(reference.tail).first((start+n)%4*iwidth),"replay tail");
    check(state.state.position==cap,"exact capacity append");
    const Input extra(cap,1);
    F extra_out(owidth,42);
    failed=false;
    try { qwen_qsa(state.state,extra.view(0,1),w.view(),extra_out,make_scratch()); }
    catch (const std::invalid_argument&) { failed=true; }
    check(failed && state.state.position==cap && extra_out.front()==42,"capacity exhaustion");
    equivalent(state.k,reference.k,"end-of-capacity mutated keys");
    equivalent(state.v,reference.v,"end-of-capacity mutated values");
    equivalent(state.pools,reference.pools,"end-of-capacity mutated pools");
    // Empty append leaves a full state and caller output untouched without
    // requiring any scratch allocations.
    qwen_qsa(state.state,{},w.view(),{},{});
    check(state.state.position==cap,"empty append");
}

// The normalized Q/K inputs remain finite but the FP32 dot overflows
// inside the worker callback. The reusable crew must be joined before the
// exception escapes, and a cold retry must overwrite the failed suffix.
void worker_failure(GqaHostMode mode) {
    ae::Workers workers(2);
    Storage state(1,false,mode,workers.size()),fresh(1,false);
    Weights normal(false),huge(false);
    std::fill(huge.q.begin(),huge.q.end(),1e20f);
    std::fill(huge.k.begin(),huge.k.end(),1e20f);
    Input in(0,1,false);
    std::fill(in.q.begin(),in.q.end(),1.f);
    std::fill(in.k.begin(),in.k.end(),1.f);
    F out(owidth),expected(owidth);
    auto scratch=state.scratch();scratch.mode=mode;scratch.workers=&workers;
    bool failed=false;
    try { qwen_qsa(state.state,in.view(0,1),huge.view(),out,scratch); }
    catch (const std::runtime_error& e) {
        failed=std::string_view(e.what())=="nonfinite GQA score";
    }
    check(failed && state.state.position==0 && std::isfinite(state.k.front()),
          "worker arithmetic failure did not preserve cursor");
    qwen_qsa(state.state,in.view(0,1),normal.view(),out,scratch);
    qwen_qsa(fresh.state,in.view(0,1),normal.view(),expected,fresh.scratch());
    check(std::memcmp(out.data(),expected.data(),out.size()*sizeof(float))==0,
          "worker failure retry differs");
}

void dense_capacity() {
    Storage state(2052,false);
    Weights w(false);
    Input in(0,1,false);
    F out(owidth);
    try { qwen_qsa(state.state,in.view(0,1),w.view(),out,state.scratch()); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("oversized indexless bank accepted");
}
}

int main() {
    scenario(0,9,false);
    scenario(0,9,true);
    scenario(5,8,true,false); // Nontrivial index projection/RoPE, cross a live tail.
    scenario(2046,10,true); // 2048 dense, 2051 tail, 2052 sparse, next group-tie.
    rejected();
    ae::Workers workers(5);
    for (auto mode:{GqaHostMode::shared4,GqaHostMode::shared8}) {
        if (!gqa_host_available(qwen_qsa_shape,mode)) continue;
        rejected(mode);
        worker_failure(mode);
        scenario(0,9,false,true,mode,&workers,{1,2});
        scenario(5,8,true,false,mode,&workers,{1,3});
        scenario(2046,10,true,true,mode,&workers,{1,5});
    }
    dense_capacity();
    std::cout << "Qwen4 CPU QSA layer checks; max abs attention " << worst_attention
              << ", key " << worst_key << ", index " << worst_index << '\n';
    return 0;
}
