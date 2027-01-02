#include "backends/cpu_attention_host.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace ae::cpu;
using ae::Workers;
using ae::Crew;
using F=std::vector<float>;
constexpr std::array modes{GqaHostMode::scalar,GqaHostMode::shared4,
                           GqaHostMode::shared8,GqaHostMode::shared12};

void check(bool ok,const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void exact(std::span<const float> a,std::span<const float> b) {
    check(a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size_bytes()),"GQA host FP32 mismatch");
}

void fill(F& x,std::mt19937& rng) {
    for (auto& v:x) v=float(int(rng()%2001)-1000)/701;
}

struct Fixture {
    GqaShape shape;
    std::size_t visible;
    F k,v,q,ref;
    std::vector<int> groups,pages;
    std::vector<GqaRow> rows;
    Fixture(GqaShape s,std::size_t context,bool sparse,bool paged,bool tied=false):shape(s) {
        std::size_t capacity=context;
        if (sparse)
            for (unsigned i=0;i<512;++i) groups.push_back(int(i*(context/4)/512));
        if (paged) {
            pages.assign((context+63)/64,-1);
            if (sparse) {
                int next=0;
                for (int group:groups) {
                    auto& p=pages[std::size_t(group)*4/64];
                    if (p<0) p=next++;
                }
                if (context%4 && pages.back()<0) pages.back()=next++;
                for (auto& p:pages) if (p>=0) p=next-1-p;
                capacity=std::size_t(next)*64;
            } else {
                // Noncontiguous and aliased logical pages; distinct logical
                // tokens still individually contribute to softmax.
                for (std::size_t j=0;j<pages.size();++j) pages[j]=int((pages.size()-j)%3);
                capacity=3*64;
            }
        }
        if (!sparse) rows.push_back({0,{}});
        rows.push_back({context-1,groups});
        visible=0;
        for (auto row:rows) visible=std::max(visible,gqa_visible_tokens(row));
        k.resize(capacity*s.kv_heads*s.dim);
        v.resize(k.size());
        q.resize(rows.size()*s.query_heads*2*s.dim);
        ref.resize(rows.size()*s.query_heads*s.dim);
        std::mt19937 rng(814119);
        fill(k,rng); fill(v,rng); fill(q,rng);
        if (tied) {
            std::fill(k.begin(),k.end(),1.f);
            for (std::size_t i=0;i<v.size();++i) v[i]=(i%3==0?-1.f:1.f)*float(i%257);
            for (std::size_t h=0;h<rows.size()*s.query_heads;++h)
                for (std::size_t d=0;d<s.dim;++d) {
                    q[(2*h)*s.dim+d]=0;
                    q[(2*h+1)*s.dim+d]=(d%2?-100.f:100.f);
                }
        }
        std::vector<std::size_t> slots(visible);
        F scores(visible);
        gqa_attention(s,{k,v,pages},rows,q,ref,{slots,scores});
    }
};

void fixture(GqaShape shape,std::size_t context,bool sparse,bool paged,bool tied=false) {
    Fixture f(shape,context,sparse,paged,tied);
    // Workers belong to caller; nonzero crew offsets and 1/2/4 worker ranges.
    Workers workers(5);
    for (unsigned n:{1u,2u,4u}) for (auto mode:modes) {
        if (!gqa_host_available(shape,mode)) continue;
        std::vector<std::size_t> slots(f.visible+2,999);
        F scratch(gqa_host_scratch_floats(shape,mode,f.visible,n)+2,42);
        F out(f.ref.size()+2,42);
        // Deliberately unaligned spans; sentinels protect both boundaries.
        gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,
                           std::span(out).subspan(1,f.ref.size()),
                           {std::span(slots).subspan(1,f.visible),std::span(scratch).subspan(1,scratch.size()-2)},
                           workers,{1,1+n},mode);
        exact(f.ref,std::span(out).subspan(1,f.ref.size()));
        check(out.front()==42 && out.back()==42 && scratch.front()==42 && scratch.back()==42 &&
              slots.front()==999 && slots.back()==999,"GQA scratch sentinel changed");
    }
}

void errors(GqaShape shape,GqaHostMode mode) {
    if (!gqa_host_available(shape,mode)) return;
    Fixture f(shape,128,false,true);
    Workers workers(2);
    F out(f.ref.size(),42),scratch(gqa_host_scratch_floats(shape,mode,f.visible,2));
    std::vector<std::size_t> slots(f.visible);
    auto valid=GqaHostScratch{slots,scratch};
    auto reject=[&](GqaKv kv,std::span<const GqaRow> rows,std::span<const float> q,
                    GqaHostScratch temp,Crew crew) {
        bool failed=false;
        try { gqa_attention_host(shape,kv,rows,q,out,temp,workers,crew,mode); }
        catch (const std::invalid_argument&) { failed=true; }
        check(failed && std::ranges::all_of(out,[](float x){return x==42;}),"malformed GQA wrote output");
    };
    reject({f.k,f.v,f.pages},f.rows,std::span(f.q).first(f.q.size()-1),valid,{0,2});
    reject({f.k,f.v,f.pages},f.rows,f.q,{std::span(slots).first(f.visible-1),scratch},{0,2});
    reject({f.k,f.v,f.pages},f.rows,f.q,{slots,std::span(scratch).first(scratch.size()-1)},{0,2});
    reject({f.k,f.v,f.pages},f.rows,f.q,valid,{1,3});
    auto rows=f.rows;
    const std::array<int,2> duplicate{1,1};
    rows.back().groups=duplicate;
    reject({f.k,f.v,f.pages},rows,f.q,valid,{0,2});
    auto pages=f.pages;
    pages.back()=-1; // First row valid, second fails.
    reject({f.k,f.v,pages},f.rows,f.q,valid,{0,2});
    reject({f.k,f.v,f.pages},f.rows,f.q,{slots,std::span(f.k).first(scratch.size())},{0,2});

    std::stop_source stop;
    stop.request_stop();
    bool cancelled=false;
    try { gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,out,valid,workers,{0,2},mode,stop.get_token()); }
    catch (const GqaHostCancelled&) { cancelled=true; }
    check(cancelled && std::ranges::all_of(out,[](float x){return x==42;}),"pre-cancelled GQA wrote output");

    // Arithmetic failure can dirty output, but no worker may remain live;
    // retry with valid inputs on the same crew and scratch.
    const auto key=f.k[f.pages[0]*64*2*256];
    f.k[f.pages[0]*64*2*256]=std::numeric_limits<float>::infinity();
    bool arithmetic=false;
    try { gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,out,valid,workers,{0,2},mode); }
    catch (const std::runtime_error&) { arithmetic=true; }
    check(arithmetic,"nonfinite GQA score accepted");
    f.k[f.pages[0]*64*2*256]=key;
    gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,out,valid,workers,{0,2},mode);
    exact(f.ref,out);

    const auto v=f.v[f.pages[0]*64*2*256];
    f.v[f.pages[0]*64*2*256]=std::numeric_limits<float>::quiet_NaN();
    arithmetic=false;
    try { gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,out,valid,workers,{0,2},mode); }
    catch (const std::runtime_error&) { arithmetic=true; }
    check(arithmetic,"nonfinite GQA result accepted");
    f.v[f.pages[0]*64*2*256]=v;
    gqa_attention_host(shape,{f.k,f.v,f.pages},f.rows,f.q,out,valid,workers,{0,2},mode);
    exact(f.ref,out);
}

void geometry() {
    check(gqa_host_scratch_floats({16,2,256},GqaHostMode::shared8,2051,4)==2*8*(2051+256),"Qwen tile pricing");
    check(gqa_host_scratch_floats({24,2,256},GqaHostMode::shared8,2051,4)==4*8*(2051+256),"Flash tile pricing");
    check(gqa_host_scratch_floats({24,2,256},GqaHostMode::shared12,2051,4)==2*12*(2051+256),"Flash12 tile pricing");
    check(!gqa_host_available({16,2,256},GqaHostMode::shared12),"Qwen12 admitted");
    check(!gqa_host_available({24,2,128},GqaHostMode::shared8),"unverified shape admitted");
    bool overflow=false;
    try { (void)gqa_host_scratch_floats({16,2,256},GqaHostMode::shared8,
                                       std::numeric_limits<std::size_t>::max(),2); }
    catch (const std::invalid_argument&) { overflow=true; }
    check(overflow,"GQA scratch overflow admitted");
}
}

int main() {
    geometry();
    fixture({6,2,7},65,false,true); // Scalar arbitrary geometry.
    for (std::size_t heads:{16u,24u}) {
        const GqaShape shape{heads,2,256};
        fixture(shape,1,false,false,true);
        fixture(shape,17,false,false);
        fixture(shape,193,false,true);
        fixture(shape,2053,true,false,true);
        fixture(shape,16387,true,true);
        fixture(shape,262143,true,true);
    }
    for (auto mode:modes) {
        errors({16,2,256},mode);
        errors({24,2,256},mode);
    }
    std::cout << "GQA host geometry, exact FP32, mapped/sparse, scratch, error and cancellation checks passed\n";
}
