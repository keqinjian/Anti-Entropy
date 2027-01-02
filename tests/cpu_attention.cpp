// Standalone offline reference check:
// c++ -std=c++20 -O2 -I src tests/cpu_attention.cpp -o /tmp/ae_cpu_attention && /tmp/ae_cpu_attention
#include "backends/cpu_attention.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace ae::cpu;
using Floats=std::vector<float>;

void require(bool ok,const char* label) {
    if (!ok) throw std::runtime_error(label);
}

Floats values(std::size_t n,unsigned seed,float amplitude=1.f) {
    std::mt19937 rng(seed);
    Floats x(n);
    for (auto& v:x) v=(int(rng()%2049)-1024)*(amplitude/1024.f);
    return x;
}

// Independent double reference. Enumerate the entire causal prefix, test
// group membership per logical token, and perform the page translation using
// the documented format directly rather than production address helpers.
std::vector<double> reference(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                              std::span<const float> qg) {
    const auto [qh,kh,dim]=shape;
    std::vector<double> out(rows.size()*qh*dim);
    for (std::size_t r=0;r<rows.size();++r) {
        const auto context=rows[r].position+1;
        std::vector<bool> keep(context/4,rows[r].groups.empty());
        for (int g:rows[r].groups) keep[g]=true;
        std::vector<std::size_t> tokens;
        for (std::size_t t=0;t<context;++t) {
            if (t/4<keep.size() && !keep[t/4]) continue;
            tokens.push_back(kv.pages.empty()?t:std::size_t(kv.pages[t/64])*64+t%64);
        }
        for (std::size_t h=0;h<qh;++h) {
            const auto group=h*kh/qh;
            const auto* q=qg.data()+(r*qh+h)*2*dim;
            std::vector<double> score;
            score.reserve(tokens.size());
            for (auto t:tokens) {
                double dot=0;
                const auto offset=(t*kh+group)*dim;
                for (std::size_t d=0;d<dim;++d) dot+=double(q[d])*kv.keys[offset+d];
                score.push_back(dot/std::sqrt(double(dim)));
            }
            const auto peak=*std::max_element(score.begin(),score.end());
            double total=0;
            for (auto& s:score) { s=std::exp(s-peak); total+=s; }
            for (std::size_t d=0;d<dim;++d) {
                double acc=0;
                for (std::size_t t=0;t<tokens.size();++t)
                    acc+=score[t]*kv.values[(tokens[t]*kh+group)*dim+d];
                out[(r*qh+h)*dim+d]=acc/total/(1.+std::exp(-double(q[dim+d])));
            }
        }
    }
    return out;
}

void compare(std::string_view label,GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
             const Floats& qg,bool chunks=true) {
    std::size_t largest=0;
    for (auto r:rows) largest=std::max(largest,gqa_visible_tokens(r));
    const auto row_size=shape.query_heads*shape.dim;
    Floats out(rows.size()*row_size),scores(largest+2,123.f);
    std::vector<std::size_t> slots(largest+2,12345);
    const GqaScratch scratch{std::span(slots).subspan(1,largest),std::span(scores).subspan(1,largest)};
    gqa_attention(shape,kv,rows,qg,out,scratch);
    const auto expected=reference(shape,kv,rows,qg);
    double max_abs=0,sum_error=0,sum_expected=0;
    for (std::size_t i=0;i<out.size();++i) {
        require(std::isfinite(out[i]),"nonfinite reference result");
        const auto e=double(out[i])-expected[i];
        max_abs=std::max(max_abs,std::abs(e));
        sum_error+=e*e;
        sum_expected+=expected[i]*expected[i];
    }
    const auto rel=std::sqrt(sum_error/std::max(sum_expected,1e-30));
    require(max_abs<5e-5 && rel<2e-4,"FP32 attention disagrees with double reference");
    if (chunks) {
        Floats split(out.size(),999);
        // Every odd split point changes neither row visibility nor reduction
        // order, even though no history or scores are saved across calls.
        for (std::size_t r=0;r<rows.size();) {
            const auto n=std::min<std::size_t>(r%3+1,rows.size()-r);
            gqa_attention(shape,kv,rows.subspan(r,n),std::span(qg).subspan(2*r*row_size,2*n*row_size),
                          std::span(split).subspan(r*row_size,n*row_size),scratch);
            r+=n;
        }
        for (std::size_t i=0;i<out.size();++i)
            require(std::bit_cast<std::uint32_t>(out[i])==std::bit_cast<std::uint32_t>(split[i]),
                    "attention changed under row chunking");
    }
    require(slots.front()==12345 && slots.back()==12345 && scores.front()==123.f && scores.back()==123.f,
            "GQA scratch canary overwritten");
    std::cout<<label<<": rows="<<rows.size()<<" max_abs="<<max_abs<<" rel_l2="<<rel<<"\n";
}

void dense() {
    constexpr GqaShape shape{16,2,256}; // Qwen4 geometry
    const std::array<GqaRow,7> rows{{{0},{1},{2},{3},{4},{5},{6}}};
    auto keys=values(10*shape.kv_heads*shape.dim,1);
    auto val=values(keys.size(),2);
    // Future KV must not be read even when the physical buffer contains it.
    for (auto i=7*shape.kv_heads*shape.dim;i<keys.size();++i)
        keys[i]=val[i]=std::numeric_limits<float>::quiet_NaN();
    auto qg=values(rows.size()*shape.query_heads*2*shape.dim,3);
    qg[shape.dim]=1000;
    qg[shape.dim+1]=-1000;
    compare("Qwen dense causal and gate extremes",shape,{keys,val},rows,qg);
}

void sparse() {
    constexpr GqaShape shape{16,2,256};
    const std::array<std::size_t,8> positions{2047,2048,2050,2051,2052,2054,4098,8195};
    constexpr std::size_t pages_count=129;
    std::vector<int> pages(pages_count);
    // Reverse physical placement with one hole, so logical group numbers
    // cannot accidentally be used directly as physical addresses.
    for (std::size_t i=0;i<pages.size();++i) pages[i]=int(pages.size()-i);
    auto keys=values((pages_count+1)*64*shape.kv_heads*shape.dim,4,.5f);
    auto val=values(keys.size(),5,.75f);
    std::fill_n(keys.begin(),64*shape.kv_heads*shape.dim,std::numeric_limits<float>::quiet_NaN());
    std::fill_n(val.begin(),64*shape.kv_heads*shape.dim,std::numeric_limits<float>::quiet_NaN());
    std::array<std::vector<int>,positions.size()> selected;
    std::array<GqaRow,positions.size()> rows;
    for (std::size_t r=0;r<rows.size();++r) {
        const auto complete=(positions[r]+1)/4;
        if (complete>512) {
            // Spread selections across old and recent complete groups.
            for (std::size_t i=0;i<512;++i) selected[r].push_back(int(i*(complete-1)/511));
        }
        rows[r]={positions[r],selected[r]};
    }
    auto qg=values(rows.size()*shape.query_heads*2*shape.dim,6,.8f);
    compare("Qwen paged dense/sparse transition and long histories",shape,{keys,val,pages},rows,qg);
}

void flash_geometry() {
    // Flash Next has 24 Q heads and uses the same packed Q/gate and
    // contiguous KV geometry. Its current strict attention remains intact.
    constexpr GqaShape shape{24,2,256};
    std::vector<int> selected;
    for (int g=0;g<513;++g)
        if (g!=127) selected.push_back(g);
    const std::array<GqaRow,2> rows{{{4},{2054,selected}}};
    auto k=values(2055*shape.kv_heads*shape.dim,17,.8f);
    auto v=values(k.size(),18);
    auto qg=values(rows.size()*shape.query_heads*2*shape.dim,19,.75f);
    compare("Flash geometry with preselected contiguous KV",shape,{k,v},rows,qg);
}

void long_sparse() {
    // Logical context at Qwen's 262144 ceiling; only referenced pages
    // need physical backing. A small geometry keeps this fixture lightweight.
    constexpr GqaShape shape{4,2,8};
    constexpr std::size_t context=262143;
    std::vector<int> pages((context+63)/64,-1), selected;
    int physical_count=0;
    auto map=[&](std::size_t t) {
        if (pages[t/64]<0) pages[t/64]=physical_count++;
    };
    for (int g=0;g<512;++g) {
        selected.push_back(g*128);
        map(std::size_t(selected.back())*4);
    }
    map(context-1); // always include the 3-token incomplete tail
    const std::array<GqaRow,2> rows{{{context-1,selected},{context,selected}}};
    auto keys=values(std::size_t(physical_count)*64*shape.kv_heads*shape.dim,7);
    auto val=values(keys.size(),8);
    auto qg=values(rows.size()*shape.query_heads*2*shape.dim,9);
    require(gqa_visible_tokens(rows[0])==2051&&gqa_visible_tokens(rows[1])==2048,
            "wrong sparse tail length");
    compare("Long sparse logical history with compact physical pages",shape,{keys,val,pages},rows,qg);
}

void edge_values() {
    // Large positive and negative scores test peak subtraction. With all
    // scores equal, both physical rows and gate remain numerically relevant.
    constexpr GqaShape shape{2,1,2};
    const Floats keys{1000,1000,-1000,-1000,1000,1000};
    const Floats val{1,3,10,30,5,7};
    const Floats qg{1000,1000,0,0,1000,-1000,0,0};
    const std::array<GqaRow,1> rows{{{2}}};
    compare("Peak subtraction and repeated score",shape,{keys,val},rows,qg);
    // Distinct logical pages may reference the same physical token data.
    // They remain distinct logical positions; duplicate GROUP IDs are invalid.
    const std::array<int,2> pages{0,0};
    const std::array<int,2> groups{0,16};
    const std::array<GqaRow,1> repeated{{{67,groups}}};
    auto k=values(64*shape.kv_heads*shape.dim,10),v=values(k.size(),11);
    compare("Repeated physical page with distinct logical groups",shape,{k,v,pages},repeated,qg);
}

void reject_invalid() {
    constexpr GqaShape shape{2,1,2};
    Floats keys(128),val(128),qg(16),out(8,17.f),scores(64),short_score(2);
    std::vector<std::size_t> slots(64),short_slot(2);
    const std::array<GqaRow,2> rows{{{0},{3}}};
    const GqaScratch scratch{slots,scores};
    auto reject=[&](auto&& test) {
        bool failed=false;
        try { test(); } catch (const std::invalid_argument&) { failed=true; }
        require(failed,"invalid GQA input accepted");
        require(std::all_of(out.begin(),out.end(),[](float v){return v==17.f;}),
                "invalid batch partly changed output");
    };
    const GqaKv kv{keys,val};
    reject([&]{gqa_attention({3,2,2},kv,rows,qg,out,scratch);});
    reject([&]{gqa_attention({2,0,2},kv,rows,qg,out,scratch);});
    reject([&]{gqa_attention({2,1,std::numeric_limits<std::size_t>::max()},kv,rows,qg,out,scratch);});
    reject([&]{gqa_attention(shape,{keys,std::span(val).first(127)},rows,qg,out,scratch);});
    reject([&]{gqa_attention(shape,kv,rows,std::span(qg).first(15),out,scratch);});
    reject([&]{gqa_attention(shape,kv,rows,qg,std::span(out).first(7),scratch);});
    reject([&]{gqa_attention(shape,kv,rows,qg,out,{slots,short_score});});
    reject([&]{gqa_attention(shape,kv,rows,qg,out,{short_slot,scores});});
    const std::array<int,3> duplicate{0,0,1};
    const std::array<int,2> reversed{1,0};
    const std::array<int,1> negative{-1},future{2};
    for (auto groups:{std::span<const int>(duplicate),std::span<const int>(reversed),
                     std::span<const int>(negative),std::span<const int>(future)}) {
        const std::array<GqaRow,2> invalid{{{0},{8,groups}}};
        reject([&]{gqa_attention(shape,kv,invalid,qg,out,scratch);});
    }
    const std::array<GqaRow,2> overflow{{{0},{std::numeric_limits<std::size_t>::max()}}};
    reject([&]{gqa_attention(shape,kv,overflow,qg,out,scratch);});
    const std::array<GqaRow,2> past_end{{{0},{64}}};
    std::vector<std::size_t> enough_slots(65);
    Floats enough_scores(65);
    reject([&]{gqa_attention(shape,kv,past_end,qg,out,{enough_slots,enough_scores});});
    const std::array<int,2> missing_page{0,-1},invalid_page{0,3};
    const std::array<int,1> truncated_page{0};
    for (auto pages:{std::span<const int>(missing_page),std::span<const int>(invalid_page),
                    std::span<const int>(truncated_page)})
        reject([&]{gqa_attention(shape,{keys,val,pages},past_end,qg,out,{enough_slots,enough_scores});});
    // Empty batch never needs or accesses KV or scratch storage.
    gqa_attention(shape,{},std::span<const GqaRow>{},{},{},{});
    std::cout<<"Malformed shapes, noncausal/duplicate selections and missing pages rejected before output\n";
}
} // namespace

int main() try {
    dense();
    sparse();
    flash_geometry();
    long_sparse();
    edge_values();
    reject_invalid();
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
