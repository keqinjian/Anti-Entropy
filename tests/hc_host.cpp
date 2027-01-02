// Standalone CPU numerical/layout reference; no weights, CUDA or GPU.
// c++ -O2 -std=c++20 -ffp-contract=off -Isrc tests/hc_host.cpp -o hc_host
#include "backends/hc_host.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace ae::cpu;

// Frozen Qwen4 shape, independent of the reference's constants.
constexpr std::size_t W=2048, R=8192, K=256, P=260, S=4;
static_assert(HcShape::width==W && HcShape::streams==S && HcShape::residual==R &&
              HcShape::rank==K && HcShape::block_low==P);
void check(bool pass,const char* detail) {
    if (!pass) throw std::runtime_error(detail);
}

template<class F>
void rejects(F&& f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("malformed host HC shape accepted");
}
double logistic(double x) { return 1.0/(1.0+std::exp(-x)); }

struct Error { double maximum=0, relative=0; };
Error compare(std::span<const float> got,std::span<const double> wanted) {
    check(got.size()==wanted.size(),"oracle shape differs");
    double err2=0,ref2=0,maxerr=0;
    for (std::size_t i=0;i<got.size();++i) {
        check(std::isfinite(got[i]),"nonfinite HC output");
        const double delta=double(got[i])-wanted[i];
        maxerr=std::max(maxerr,std::abs(delta));
        err2+=delta*delta;ref2+=wanted[i]*wanted[i];
    }
    const double relative=std::sqrt(err2/std::max(ref2,1e-24));
    check(maxerr<=2e-5 && relative<=5e-6,"HC reference tolerance exceeded");
    return {maxerr,relative};
}

std::vector<double> norm_reference(std::span<const double> h,std::span<const float> gamma) {
    std::vector<double> dst(h.size());
    for (std::size_t first=0;first<h.size();first+=W) {
        double power=0;
        for (std::size_t i=first;i<first+W;++i) power+=h[i]*h[i];
        const double rms=std::sqrt(power/W+1e-6);
        for (std::size_t i=first;i<first+W;++i) dst[i]=h[i]/rms*gamma[i%R];
    }
    return dst;
}

void compare_reference() {
    constexpr std::size_t rows=5;
    std::vector<float> residual(rows*R), gamma(R), normalized(rows*R), gate(rows*R),
        low(rows*P), packed(rows*K), mixed(rows*W), update(rows*W);
    std::mt19937 random(0xAE0819b);
    auto fill=[&](auto& values,float scale,float shift=0.f) {
        for(auto& x:values) x=scale*(int(random()%2001)-1000)/1000.f+shift;
    };
    fill(residual,3.f); fill(gamma,.75f,1.f); fill(gate,10.f);
    fill(low,14.f); fill(update,.5f);
    // Include independent zero and weak streams plus very large +/- gates.
    std::fill_n(residual.begin()+W,W,0.f);
    for (std::size_t i=2*W;i<3*W;++i) residual[i]*=1e-4f;
    gate[1]=-100.f;gate[W+1]=100.f;
    low[0]=-400.f;low[1]=400.f;
    low[K]=-400.f;low[K+1]=400.f;low[P+K+3]=0.f;
    const auto original=residual, raw_low=low;
    const std::vector<double> original_d(original.begin(),original.end());
    const auto want_norm=norm_reference(original_d,gamma);
    hc_norm(residual,gamma,normalized);
    const auto norm_error=compare(normalized,want_norm);
    auto inplace_norm=residual;
    hc_norm(inplace_norm,gamma,inplace_norm);
    check(inplace_norm==normalized && residual==original,"HC in-place norm or source preservation");

    std::vector<double> expected_packed(rows*K), expected_gains(rows*S);
    for (std::size_t i=0;i<rows;++i) {
        for (std::size_t j=0;j<K;++j) {
            double a=double(raw_low[i*P+j])/4;
            expected_packed[i*K+j]=a*logistic(a);
        }
        for (std::size_t j=0;j<S;++j)
            expected_gains[i*S+j]=2*logistic(double(raw_low[i*P+K+j])/4);
    }
    hc_activate(low,P,packed);
    const auto activate_error=compare(packed,expected_packed);
    auto inplace_low=raw_low;
    hc_activate(inplace_low,P);
    std::vector<float> gains;
    for (std::size_t i=0;i<rows;++i) {
        check(std::equal(low.begin()+i*P,low.begin()+i*P+K,raw_low.begin()+i*P),"packed mode changed raw rank");
        check(std::equal(inplace_low.begin()+i*P,inplace_low.begin()+i*P+K,packed.begin()+i*K),"pitched vs packed activation");
        for (std::size_t j=0;j<S;++j) {
            check(inplace_low[i*P+K+j]==low[i*P+K+j],"injection gain changed across packing");
            gains.push_back(low[i*P+K+j]);
        }
    }
    compare(gains,expected_gains);
    // Final readout has 256 columns, without the four injection logits.
    std::vector<float> final_low(rows*K), final_packed(rows*K);
    for (std::size_t i=0;i<rows;++i)
        std::copy_n(raw_low.begin()+i*P,K,final_low.begin()+i*K);
    auto final_raw=final_low;
    hc_activate(final_low,K,final_packed);
    check(final_low==final_raw && final_packed==packed,"final readout pitch mismatch");

    std::vector<double> expected_mix(rows*W);
    for (std::size_t r=0;r<rows;++r) for (std::size_t i=0;i<W;++i) {
        double weighted=0;
        for (std::size_t stream=0;stream<S;++stream) {
            const auto j=r*R+stream*W+i;
            weighted+=want_norm[j]*logistic(gate[j]);
        }
        expected_mix[r*W+i]=weighted/4;
    }
    hc_combine(normalized,gate,mixed);
    const auto mix_error=compare(mixed,expected_mix);

    auto expected_state=original_d;
    for (std::size_t r=0;r<rows;++r) for (std::size_t s=0;s<S;++s)
        for (std::size_t i=0;i<W;++i)
            expected_state[r*R+s*W+i]+=double(update[r*W+i])*expected_gains[r*S+s];
    hc_inject(residual,update,low);
    const auto inject_error=compare(residual,expected_state);
    hc_norm(residual,gamma,normalized);
    const auto next_error=compare(normalized,norm_reference(expected_state,gamma));
    std::cout<<"HC max abs norm "<<norm_error.maximum<<", activation "<<activate_error.maximum
             <<", combine "<<mix_error.maximum<<", inject "<<inject_error.maximum
             <<", next norm "<<next_error.maximum<<"; combine relL2 "<<mix_error.relative<<'\n';
}

void impulse_and_shapes() {
    std::vector<float> h(R,0), gamma(R,1), normalized(R), gate(R,0), out(W),
        low(P,0), packed(K), update(W,0);
    // Hand-derived: stream values 1,2,3,4 * sigmoid(0) / 4 -> 1.25.
    for (std::size_t s=0;s<S;++s) normalized[s*W+7]=float(s+1);
    hc_combine(normalized,gate,out);
    check(out[7]==1.25f && out[8]==0.f,"HC stream accumulation or denominator");
    low[K]=-400.f; low[K+1]=400.f; low[K+2]=0.f; low[K+3]=0.f;
    low[3]=4.f;
    hc_activate(low,P);
    check(low[K]==0.f && low[K+1]==2.f && low[K+2]==1.f &&
          std::abs(low[3]-.73105858f)<1e-7f,"HC activation scale or gate range");
    for (std::size_t s=0;s<S;++s) h[s*W+7]=float(s+1);
    update[7]=3.f;
    hc_inject(h,update,low);
    check(h[7]==1.f && h[W+7]==8.f && h[2*W+7]==6.f && h[3*W+7]==7.f &&
          h[W+8]==0.f,"HC injection changed unrelated positions or omitted initial residual");
    // Recompute normalization only after injection; compare the original
    // state with the post-injection data to catch order differences.
    auto expected_norm=norm_reference(std::vector<double>(h.begin(),h.end()),gamma);
    hc_norm(h,gamma,normalized);
    compare(normalized,expected_norm);

    const auto saved_h=h, saved_low=low, saved_norm=normalized, saved_out=out, saved_packed=packed;
    rejects([&]{hc_norm(std::span(h).first(R-1),gamma,std::span(normalized).first(R-1));});
    rejects([&]{hc_norm(h,std::span(gamma).first(R-1),normalized);});
    rejects([&]{hc_norm(h,gamma,std::span(normalized).first(R-1));});
    rejects([&]{hc_activate(low,0);});
    rejects([&]{hc_activate(low,K);});
    rejects([&]{hc_activate(std::span(low).first(P-1),P);});
    rejects([&]{hc_activate(low,P,std::span(packed).first(K-1));});
    rejects([&]{hc_combine(std::span(normalized).first(R-1),gate,out);});
    rejects([&]{hc_combine(normalized,std::span(gate).first(R-1),out);});
    rejects([&]{hc_combine(normalized,gate,std::span(out).first(W-1));});
    rejects([&]{hc_inject(std::span(h).first(R-1),update,low);});
    rejects([&]{hc_inject(h,std::span(update).first(W-1),low);});
    rejects([&]{hc_inject(h,update,std::span(low).first(K));});
    hc_norm({},gamma,{});
    hc_activate({},P);
    hc_activate({},K);
    hc_combine({}, {}, {});
    hc_inject({}, {}, {});
    check(h==saved_h && low==saved_low && normalized==saved_norm && out==saved_out &&
          packed==saved_packed,"invalid shape modified caller-owned buffers");
}
} // namespace

int main() try {
    impulse_and_shapes();
    compare_reference();
    std::cout<<"Qwen4 HC numerical/layout/injection checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
