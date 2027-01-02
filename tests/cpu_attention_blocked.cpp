#include "backends/cpu_attention_blocked.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace ae::cpu;
using ae::Workers;
using F=std::vector<float>;

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
void exact(std::span<const float> a,std::span<const float> b) {
    check(a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size_bytes())),
          "blocked GQA FP32 mismatch");
}
struct Fixture {
    GqaShape shape;
    std::vector<std::vector<int>> groups;
    std::vector<GqaRow> rows;
    std::vector<int> pages;
    F k,v,q,ref;
    std::size_t visible=0;
    Fixture(GqaShape shape,std::vector<std::size_t> positions,
            std::vector<std::vector<int>> groups,bool paged,bool aliased,bool tied=false)
        :shape(shape),groups(std::move(groups)) {
        std::size_t capacity=0;
        for (std::size_t r=0;r<positions.size();++r) {
            rows.push_back({positions[r],this->groups[r]});
            capacity=std::max(capacity,positions[r]+1);
            visible=std::max(visible,gqa_visible_tokens(rows.back()));
        }
        if (paged) {
            pages.assign(capacity/64+(capacity%64!=0),-1);
            int next=0;
            for (auto row:rows) detail::gqa_tokens(row,[&](std::size_t t) {
                if (pages[t/64]<0) pages[t/64]=next++;
            });
            for (auto& page:pages) if (page>=0)
                page=aliased?(next-1-page)%3:next-1-page;
            capacity=std::size_t(aliased?std::min(next,3):next)*64;
        }
        k.resize(capacity*shape.kv_heads*shape.dim);
        v.resize(k.size());
        ref.resize(rows.size()*shape.query_heads*shape.dim);
        q.resize(2*ref.size());
        std::mt19937 rng(38717);
        for (auto* data:{&k,&v,&q}) for (auto& x:*data)
            x=float(int(rng()%2001)-1000)/701;
        if (tied) {
            std::fill(k.begin(),k.end(),1.f);
            for (std::size_t i=0;i<v.size();++i) v[i]=(i%3==0?-1.f:1.f)*float(i%257);
            for (std::size_t h=0;h<rows.size()*shape.query_heads;++h)
                for (std::size_t d=0;d<shape.dim;++d) {
                    q[(2*h)*shape.dim+d]=0;
                    q[(2*h+1)*shape.dim+d]=d%2?-100.f:100.f;
                }
        }
        std::vector<std::size_t> slots(visible);
        F scores(visible);
        gqa_attention(shape,{k,v,pages},rows,q,ref,{slots,scores});
    }
    GqaKv kv() const { return {k,v,pages}; }
};

void exercise(const Fixture& f,Workers& workers) {
    for (auto mode:{GqaHostMode::shared4,GqaHostMode::shared8}) {
        if (!gqa_blocked_available(f.shape,mode)) continue;
        for (unsigned n:{1u,2u,4u}) {
            const auto need=gqa_blocked_scratch(f.shape,f.rows,!f.pages.empty(),mode,n);
            std::vector<GqaBlockRun> runs(need.runs+2,{123,456,789});
            F temp(need.worker_floats+2,42),out(f.ref.size()+2,42);
            gqa_attention_blocked(f.shape,f.kv(),f.rows,f.q,std::span(out).subspan(1,f.ref.size()),
                {std::span(runs).subspan(1,need.runs),std::span(temp).subspan(1,need.worker_floats)},
                workers,{1,1+n},mode);
            exact(f.ref,std::span(out).subspan(1,f.ref.size()));
            check(out.front()==42 && out.back()==42 && temp.front()==42 && temp.back()==42 &&
                  runs.front().mask==789 && runs.back().mask==789,"blocked GQA scratch sentinel changed");
        }
    }
}
void run_fixtures(GqaShape shape) {
    Workers workers(5);
    // Reversed and nonconsecutive positions, page boundary, odd final row.
    exercise(Fixture(shape,{129,63,64,0,65},{{},{},{},{},{}},false,false),workers);
    exercise(Fixture(shape,{129,63,64,0,65},{{},{},{},{},{}},true,true),workers);
    exercise(Fixture(shape,{66,67,130},{{},{},{}},true,true,true),workers);
    // The first row's live tail intersects the second's complete group.
    exercise(Fixture(shape,{2050,2051,2055,4099,262142},
                     {{0,15,16,511},{1,15,16,512},{0,512,513},{1,16,1023},{0,16,65534}},
                     true,true),workers);
    // A dense row and sparse row in the same tile, disjoint and shared groups.
    exercise(Fixture(shape,{129,513,514,515},{{},{0,16,100},{1,17,127},{1,17,128}},true,false),workers);
    std::vector<int> a,b;
    for (int g=0;g<512;++g) {
        a.push_back(g*113);
        b.push_back(g<256?g*113:g*113+1);
    }
    // Long logical history and 512 selected groups, random values in a
    // compact alias fixture to independently verify the repeated-token order.
    exercise(Fixture(shape,{262142,262143},{a,b},true,true),workers);
    exercise(Fixture(shape,{}, {},false,false),workers);
    std::mt19937 rng(6139);
    for (unsigned i=0;i<4;++i) {
        std::vector<std::size_t> positions;
        std::vector<std::vector<int>> groups(5);
        for (auto& row:groups) {
            const std::size_t context=1+rng()%200;
            positions.push_back(context-1);
            if (rng()%2) for (std::size_t g=0;g<context/4;++g)
                if (rng()%3==0) row.push_back(int(g));
        }
        exercise(Fixture(shape,positions,groups,true,true),workers);
    }
}

void errors() {
    const GqaShape shape{16,2,256};
    check(!gqa_blocked_available(shape,GqaHostMode::scalar),"scalar blocked candidate advertised");
    check(!gqa_blocked_available({16,2,128},GqaHostMode::shared8),"unsupported geometry advertised");
    check(!gqa_blocked_available({24,2,256},GqaHostMode::shared12),"rejected shared12 advertised");
    const std::array dense{GqaRow{64,{}},GqaRow{129,{}}};
    const auto dense_price=gqa_blocked_scratch(shape,dense,false,GqaHostMode::shared8,2);
    check(dense_price.runs==4 && dense_price.worker_floats==2*2*8*(130+256),"blocked dense scratch pricing");
    if (!gqa_blocked_available(shape,GqaHostMode::shared8)) return;
    Fixture f(shape,{64,129},{{},{}},true,false);
    constexpr auto mode=GqaHostMode::shared8;
    Workers workers(2);
    const auto need=gqa_blocked_scratch(shape,f.rows,true,mode,2);
    F out(f.ref.size(),42),temp(need.worker_floats);
    std::vector<GqaBlockRun> runs(need.runs);
    GqaBlockScratch good{runs,temp};
    auto rejected=[&](GqaKv kv,std::span<const GqaRow> rows,std::span<const float> q,
                       GqaBlockScratch scratch,ae::Crew crew) {
        bool failed=false;
        try {gqa_attention_blocked(shape,kv,rows,q,out,scratch,workers,crew,mode);}
        catch (const std::invalid_argument&) {failed=true;}
        check(failed && std::ranges::all_of(out,[](float v){return v==42;}),"blocked structural error wrote output");
    };
    rejected(f.kv(),f.rows,std::span(f.q).first(f.q.size()-1),good,{0,2});
    rejected(f.kv(),f.rows,f.q,{std::span(runs).first(runs.size()-1),temp},{0,2});
    rejected(f.kv(),f.rows,f.q,{runs,std::span(temp).first(temp.size()-1)},{0,2});
    rejected(f.kv(),f.rows,f.q,good,{1,3});
    rejected(f.kv(),f.rows,f.q,{runs,std::span(f.k).first(temp.size())},{0,2});
    auto rows=f.rows;
    const std::array duplicate{0,0};
    rows.back().groups=duplicate;
    rejected(f.kv(),rows,f.q,good,{0,2});
    auto pages=f.pages;
    pages.back()=-1; // Only a later row references this page.
    rejected({f.k,f.v,pages},f.rows,f.q,good,{0,2});
    const std::array outside{0,32};
    rows.back().groups=outside;
    rejected(f.kv(),rows,f.q,good,{0,2});

    std::stop_source stop;
    stop.request_stop();
    bool cancelled=false;
    try {gqa_attention_blocked(shape,f.kv(),f.rows,f.q,out,good,workers,{0,2},mode,stop.get_token());}
    catch (const GqaHostCancelled&) {cancelled=true;}
    check(cancelled && std::ranges::all_of(out,[](float v){return v==42;}),"pre-cancelled blocked GQA wrote output");

    // A worker may throw while another is still computing. The call must
    // join everything before we can restore the fixture and retry.
    const auto slot=std::size_t(f.pages[0])*64*2*256;
    for (auto* bank:{&f.k,&f.v}) {
        const auto saved=(*bank)[slot];
        (*bank)[slot]=std::numeric_limits<float>::infinity();
        bool failed=false;
        try {gqa_attention_blocked(shape,f.kv(),f.rows,f.q,out,good,workers,{0,2},mode);}
        catch (const std::runtime_error&) {failed=true;}
        check(failed,"nonfinite blocked GQA accepted");
        (*bank)[slot]=saved;
        gqa_attention_blocked(shape,f.kv(),f.rows,f.q,out,good,workers,{0,2},mode);
        exact(f.ref,out);
    }
}
} // namespace

int main() {
    try {
        run_fixtures({16,2,256});
        run_fixtures({24,2,256});
        errors();
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
    std::cout<<"Blocked GQA row pairs, page aliases, causal tails, bounded scratch and joined errors passed\n";
}
