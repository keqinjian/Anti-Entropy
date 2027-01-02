#include "backends/cpu_ple.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace ae::cpu;
using F = std::vector<float>;
using D = std::vector<double>;

void check(bool ok,const char* name) {
    if (!ok) throw std::runtime_error(name);
}

float fixture(std::size_t i,unsigned salt) {
    // Deterministic small signed values, no real model.
    return float(int((i*37+salt*19+(i/17)*13)%101)-50)/40;
}

F data(std::size_t n,unsigned salt) {
    F x(n);
    for (std::size_t i=0;i<n;++i) x[i]=fixture(i,salt);
    return x;
}

struct Test {
    PleShape shape;
    std::size_t start,rows,stride;
    F h,k,v,nk,nq,nc,conv,ring;
    D full; // All historical normalized gates, not a ring.
    Test(PleShape s,std::size_t start,std::size_t rows):
        shape(s),start(start),rows(rows),stride(s.width*s.streams),
        h(data(rows*stride,1)),k(data(rows*stride,2)),v(data(rows*s.width,3)),
        nk(data(stride,4)),nq(data(stride,5)),nc(data(stride,6)),conv(data(4*stride,7)),
        ring(9*stride),full((start+rows)*stride) {
        for (std::size_t p=0;p<start;++p) for (std::size_t j=0;j<stride;++j) {
            const auto x=fixture(p*stride+j,8);
            full[p*stride+j]=x;
            ring[p%9*stride+j]=x;
        }
    }

    PleWeights weights() const { return {nk,nq,nc,conv}; }
    void apply(std::span<float> dst,std::span<float> history,std::size_t first,std::size_t count) const {
        apply_ple(shape,start+first,count,dst.subspan(first*stride,count*stride),
                  std::span(k).subspan(first*stride,count*stride),
                  std::span(v).subspan(first*shape.width,count*shape.width),weights(),history);
    }
};

// Independent high-precision oracle: materialize each normalized key/query
// and each gated value in double; use absolute indexing into the entire
// preceding history. No modulo addressing, no shared input reduction.
D direct(Test& t) {
    const auto [width,streams]=t.shape;
    D h(t.h.begin(),t.h.end());
    auto logistic=[](double x) { return .5*(1+std::tanh(x/2)); };
    auto normalize=[](D& vector,std::span<const float> w) {
        double ss=0;
        for (double x:vector) ss+=x*x;
        const double den=std::sqrt(ss/vector.size()+1e-6);
        for (std::size_t j=0;j<vector.size();++j) vector[j]=vector[j]/den*w[j];
    };
    for (std::size_t i=0;i<t.rows;++i) for (std::size_t s=0;s<streams;++s) {
        const auto col=s*width, offset=i*t.stride+col, position=t.start+i;
        D key(t.k.begin()+offset,t.k.begin()+offset+width);
        D query(h.begin()+offset,h.begin()+offset+width);
        normalize(key,std::span(t.nk).subspan(col,width));
        normalize(query,std::span(t.nq).subspan(col,width));
        double score=0;
        for (std::size_t j=0;j<width;++j) score+=key[j]*query[j];
        score/=std::sqrt(double(width));
        const double gate=score==0 ? .5 : logistic(std::copysign(std::sqrt(std::max(std::abs(score),1e-6)),score));
        D gated(width);
        for (std::size_t j=0;j<width;++j) gated[j]=gate*t.v[i*width+j];
        auto normalized=gated;
        normalize(normalized,std::span(t.nc).subspan(col,width));
        for (std::size_t j=0;j<width;++j) {
            t.full[position*t.stride+col+j]=normalized[j];
            double conv=0;
            for (unsigned tap=0;tap<4;++tap) {
                const unsigned lag=9-3*tap;
                if (position>=lag) conv+=t.conv[4*(col+j)+tap]*t.full[(position-lag)*t.stride+col+j];
            }
            h[offset+j]+=gated[j]+conv*logistic(conv);
        }
    }
    return h;
}

double worst=0;
void near(double ref,float actual) {
    const double delta=std::abs(ref-actual);
    worst=std::max(worst,delta);
    if (!(delta<=2e-5+2e-5*std::abs(ref))) {
        std::cerr << "reference=" << ref << " actual=" << actual << " delta=" << delta << '\n';
        throw std::runtime_error("PLE direct history mismatch");
    }
}

void compare(PleShape shape,std::size_t start,std::size_t rows) {
    Test t(shape,start,rows);
    auto h=t.h, ring=t.ring;
    t.apply(h,ring,0,rows);
    auto reference=direct(t);
    for (std::size_t i=0;i<h.size();++i) near(reference[i],h[i]);
    // Convert only the final nine absolute rows to ring coordinates.
    const auto end=start+rows;
    for (std::size_t p=end>9?end-9:0;p<end;++p)
        for (std::size_t j=0;j<t.stride;++j)
            near(t.full[p*t.stride+j],ring[p%9*t.stride+j]);
    if (end<9) for (std::size_t p=end;p<9;++p)
        for (std::size_t j=0;j<t.stride;++j) near(0,ring[p*t.stride+j]);

    for (auto chunk: {1u,2u,3u,8u,16u}) {
        auto split_h=t.h, split_ring=t.ring;
        for (std::size_t i=0;i<rows;i+=chunk)
            t.apply(split_h,split_ring,i,std::min(rows-i,std::size_t(chunk)));
        check(split_h==h && split_ring==ring,"PLE chunk changes scalar results");
    }
}

void hand_check() {
    Test t({1,1},12,2);
    t.h={0.f,0.f};
    t.k={0.f,0.f};
    t.v={2.f,-2.f};
    t.nk=t.nq={1.f};
    t.nc={0.f};
    t.conv={1.f,0.f,0.f,0.f};
    t.ring.assign(9,0.f);
    t.ring[3]=2;
    t.ring[4]=-2;
    t.apply(t.h,t.ring,0,2);
    near(1+2/(1+std::exp(-2.0)),t.h[0]);
    near(-1-2/(1+std::exp(2.0)),t.h[1]);
    check(t.ring[3]==0 && t.ring[4]==0,"lag nine not retired");

    // Nonzero near-zero scores use signed sqrt(eps), exactly zero uses .5.
    for (float sign:{-1.f,0.f,1.f}) {
        F h{1.f}, k{sign*1e-12f}, v{2.f}, w{1.f}, conv(4), ring(9);
        apply_ple({1,1},0,1,h,k,v,{w,w,w,conv},ring);
        const double gate=sign==0 ? .5 : 1/(1+std::exp(-sign*.001));
        near(1+2*gate,h.front());
    }
}

void large_position() {
    const Test t({5,3},11,2);
    constexpr auto start=std::numeric_limits<std::size_t>::max()-2;
    auto near_end=t.h,small=t.h,near_ring=t.ring,small_ring=t.ring;
    apply_ple(t.shape,start,2,near_end,t.k,t.v,t.weights(),near_ring);
    apply_ple(t.shape,start%9,2,small,t.k,t.v,t.weights(),small_ring);
    check(near_end==small && near_ring==small_ring,"large PLE position changed ring phase");
}

void reject_invalid() {
    const Test t({5,3},11,3);
    auto h=t.h,ring=t.ring;
    auto reject=[&](PleShape shape,std::size_t start,std::size_t rows,std::span<float> dst,
                    std::span<const float> key,std::span<const float> value,
                    PleWeights w,std::span<float> history) {
        try {
            apply_ple(shape,start,rows,dst,key,value,w,history);
        } catch (const std::invalid_argument&) {
            check(h==t.h && ring==t.ring,"invalid PLE mutated state");
            return;
        }
        throw std::runtime_error("invalid PLE accepted");
    };
    auto w=t.weights();
    reject({0,3},t.start,t.rows,h,t.k,t.v,w,ring);
    reject({std::numeric_limits<std::size_t>::max(),3},t.start,t.rows,h,t.k,t.v,w,ring);
    reject(t.shape,t.start,std::numeric_limits<std::size_t>::max(),h,t.k,t.v,w,ring);
    reject(t.shape,std::numeric_limits<std::size_t>::max(),t.rows,h,t.k,t.v,w,ring);
    reject(t.shape,t.start,t.rows,std::span(h).first(h.size()-1),t.k,t.v,w,ring);
    reject(t.shape,t.start,t.rows,h,std::span(t.k).first(t.k.size()-1),t.v,w,ring);
    reject(t.shape,t.start,t.rows,h,t.k,std::span(t.v).first(t.v.size()-1),w,ring);
    reject(t.shape,t.start,t.rows,h,t.k,t.v,w,std::span(ring).first(ring.size()-1));
    auto check_weight=[&](auto member) {
        auto bad=w;
        bad.*member=(bad.*member).first((bad.*member).size()-1);
        reject(t.shape,t.start,t.rows,h,t.k,t.v,bad,ring);
    };
    check_weight(&PleWeights::norm_key);
    check_weight(&PleWeights::norm_query);
    check_weight(&PleWeights::norm_conv);
    check_weight(&PleWeights::conv);
    reject(t.shape,t.start,t.rows,h,h,t.v,w,ring);
    reject(t.shape,t.start,t.rows,h,std::span(ring).first(h.size()),t.v,w,ring);
    reject(t.shape,t.start,t.rows,std::span(ring).first(h.size()),t.k,t.v,w,ring);
    auto alias=w;
    alias.norm_query=std::span(h).first(t.stride);
    reject(t.shape,t.start,t.rows,h,t.k,t.v,alias,ring);
    // Empty tile is an explicit no-op with otherwise valid weights/state.
    apply_ple(t.shape,t.start,0,{},{},{},w,ring);
    check(ring==t.ring,"empty PLE changed history");
}
}

int main() {
    hand_check();
    large_position();
    reject_invalid();
    for (auto n:{1u,2u,3u,8u,16u,31u,32u,33u,48u,49u}) {
        for (auto start:{0u,2u,8u,9u,14u,15u,26u}) compare({7,3},start,n);
        compare({2048,4},14,n);
        compare({2048,4},15,n);
    }
    std::cout << "CPU PLE direct history and chunking checks; max abs difference " << worst << '\n';
}
