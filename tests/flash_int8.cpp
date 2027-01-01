#include "flash/matrix_int8.hpp"

#include <cfenv>
#include <iostream>
#include <limits>
#include <random>

using namespace ae::flash::detail;
using ae::flash::max_rows;
namespace q=ae::flash::quant;

static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static void rejects(auto run) {
    try { run(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid INT8 projection accepted");
}

static void check_pack(const PackedInput& a,const float* x) {
    check(a.blocks.size()==size_t(a.rows)*(a.cols/32),"packed shape");
    for (const auto& b:a.blocks) {
        float m=0;
        for (unsigned j=0;j<32;++j) m=std::max(m,std::abs(x[j]));
        const float d=m/127;
        check(std::bit_cast<unsigned>(b.scale)==std::bit_cast<unsigned>(d),"scale mismatch");
        for (unsigned j=0;j<32;++j) {
            const auto expected=d?int(std::clamp(std::round(x[j]/d),-127.f,127.f)):0;
            check(b.values[j]==expected,"INT8 rounding or order mismatch");
        }
        x+=32;
    }
}

static void packing() {
    std::array<float,64> x{};
    x[0]=127;
    x[1]=-127;
    x[2]=.5f;
    x[3]=-.5f;
    x[4]=std::nextafter(.5f,0.f);
    x[5]=-x[4];
    x[6]=std::nextafter(2.5f,3.f);
    x[7]=-x[6];
    x[8]=1.5f;
    x[9]=-1.5f;
    const auto a=pack_int8(x.data(),32,2);
    check(bool(a),"boundary pack");
    check_pack(*a,x.data());
    check(!pack_int8(x.data(),33,1) && !pack_int8(x.data(),32,0) &&
          !pack_int8(x.data(),0,1) && !pack_int8(nullptr,32,1) &&
          !pack_int8(x.data(),32,17),"invalid packing shape");
    for (float invalid:{std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::max()}) {
        x[31]=invalid;
        check(!pack_int8(x.data(),32,2),"invalid activation accepted");
    }
    x.fill(0);
    x[0]=std::numeric_limits<float>::denorm_min();
    check(!pack_int8(x.data(),32,2),"extremely small scale accepted");
}

static void rounding_modes() {
    // Restore the caller's full floating-point environment even on failure.
    struct Restore {
        std::fenv_t env{};
        bool saved=std::fegetenv(&env)==0;
        ~Restore() { if (saved) std::fesetenv(&env); }
    } restore;
    if (!restore.saved) return;
    std::array<float,32> x{};
    x[0]=127.f; x[1]=-.5f;
    auto directed=[&](int mode) {
        if (std::fesetround(mode)!=0 || std::fegetround()!=mode) return;
        check(!pack_int8(x.data(),32,1),"directed rounding should use FP32 fallback");
        check(std::fegetround()==mode,"packing changed caller rounding mode");
    };
#ifdef FE_DOWNWARD
    directed(FE_DOWNWARD);
#endif
#ifdef FE_UPWARD
    directed(FE_UPWARD);
#endif
#ifdef FE_TOWARDZERO
    directed(FE_TOWARDZERO);
#endif
#ifdef FE_TONEAREST
    if (std::fesetround(FE_TONEAREST)==0 && std::fegetround()==FE_TONEAREST)
        check(bool(pack_int8(x.data(),32,1)),"nearest rounding should allow INT8 packing");
#endif
}

static void scales(const Codec& c,std::vector<Byte>& w,std::mt19937& rng) {
    // Exercise both positive and negative finite half scales, signed zero,
    // half subnormals and the largest finite half. Keep arbitrary code bits.
    constexpr std::uint16_t cases[]{0,0x8000,1,0x8001,0x0400,0x8400,0x3c00,0xbc00,0x7bff,0xfbff,0x2e66};
    auto half=[&](Byte* p) {
        const auto bits=cases[rng()%std::size(cases)];
        p[0]=Byte(bits);
        p[1]=Byte(bits>>8);
    };
    for (size_t j=0;j<w.size();j+=c.bytes) {
        auto* p=w.data()+j;
        for (unsigned k=0;k<c.bytes;++k) p[k]=Byte(rng());
        if (c.name=="Q6_K") half(p+208);
        else {
            half(p);
            if (c.name=="Q2_0") half(p+18);
        }
    }
}

static void compare(const Projection& p,const PackedInput& a,const float* result) {
    std::vector<float> w(p.cols);
    const size_t stride=size_t(p.cols/p.code.width)*p.code.bytes;
    for (unsigned j=0;j<p.out;++j) {
        expand(p.code,p.data+j*stride,p.cols,w.data());
        for (unsigned i=0;i<a.rows;++i) {
            double ref=0,abs_sum=0;
            for (unsigned k=0;k<p.cols;++k) {
                const auto& b=a.blocks[i*(p.cols/32)+k/32];
                const double term=double(w[k])*float(b.scale*b.values[k%32]);
                ref+=term;
                abs_sum+=std::abs(term);
            }
            if (std::abs(ref-result[i*p.out+j])>2e-5*abs_sum+1e-6 ||
                !std::isfinite(result[i*p.out+j]))
                throw std::runtime_error(std::string(p.code.name)+": reconstructed input dot mismatch");
        }
    }
}

static void q2_bytes() {
    const Codec& c=*std::ranges::find(q::codecs,std::string_view("Q2_0"),&Codec::name);
    constexpr unsigned cols=128,out=256,rows=4;
    std::vector<Byte> weights(c.bytes*out);
    for (unsigned j=0;j<out;++j) {
        auto* p=weights.data()+j*c.bytes;
        for (unsigned h=0;h<2;++h) {
            auto* q=p+18*h;
            q[0]=0;
            q[1]=0x3c;
            std::fill_n(q+2,16,Byte(j));
        }
    }
    std::array<float,rows*cols> x{};
    for (unsigned i=0;i<rows;++i)
        for (unsigned k=i;k<cols;k+=4) x[i*cols+k]=127.f;
    const auto a=pack_int8(x.data(),cols,rows);
    check(bool(a),"Q2 packing");
    std::array<float,rows*out> y{};
    rows_int8({c,cols,out,weights.data()},0,out,*a,y.data());
    for (unsigned i=0;i<rows;++i)
        for (unsigned j=0;j<out;++j)
            check(y[i*out+j]==float(32*127*(int((j>>(2*i))&3)-1)),"Q2 packed byte permutation");
}

static void projection(const Codec& c,std::mt19937& rng) {
    constexpr unsigned cols=512,out=7;
    std::vector<Byte> weights(size_t(cols/c.width)*c.bytes*out);
    scales(c,weights,rng);
    Projection p{c,cols,out,weights.data()};
    std::vector<float> x(max_rows*cols);
    for (unsigned i=0;i<x.size();++i) x[i]=float(int(rng()%20001)-10000)/2000;
    // Endpoints, an all-zero block and adversarial signs at byte boundaries.
    std::fill_n(x.data(),32,0.f);
    for (unsigned i=0;i<32;++i) x[32+i]=i<16?127.f:-127.f;
    if (c.name=="Q8_0") {
        // Exercise -128 (the signed absolute value has the same byte bits,
        // but maddubs interprets the coefficient as unsigned).
        weights[34]=0;
        weights[35]=0x3c;
        std::fill_n(weights.data()+36,32,Byte(128));
    }
    for (unsigned rows=1;rows<=max_rows;++rows) {
        auto a=pack_int8(x.data(),cols,rows);
        check(bool(a),"activation pack");
        check_pack(*a,x.data());
        constexpr float sentinel=-1234567.f;
        std::vector<float> result(rows*out,sentinel),whole(rows*out);
        rows_int8(p,0,0,*a,nullptr);
        rows_int8(p,3,6,*a,result.data());
        for (unsigned i=0;i<rows;++i)
            for (unsigned j:{0u,1u,2u,6u}) check(result[i*out+j]==sentinel,"projection wrote outside range");
        rows_int8(p,6,7,*a,result.data());
        rows_int8(p,0,3,*a,result.data());
        rows_int8(p,0,out,*a,whole.data());
        check(result==whole,"split projection differs");
        compare(p,*a,result.data());
        rejects([&]{ rows_int8(p,0,out+1,*a,whole.data()); });
        if (rows==1) {
            auto bad=p;
            bad.cols=32;
            rejects([&]{ rows_int8(bad,0,out,*a,whole.data()); });
            a->blocks.pop_back();
            rejects([&]{ rows_int8(p,0,out,*a,whole.data()); });
        }
    }
}

int main() try {
    for (const auto& c:q::codecs)
        check(int8_codec(c)==(c.name!="Q4_K" && c.name!="Q5_K"),"codec eligibility");
    check(!int8_codec(bf16),"BF16 should stay strict");
    auto wrong=q::codecs[0];
    wrong.bytes++;
    check(!int8_codec(wrong),"wrong codec geometry accepted");
    if (!int8_supported()) {
        std::array<float,32> x{};
        check(!pack_int8(x.data(),32,1),"packed input on unsupported host");
        std::cout << "INT8 unavailable: fallback checked\n";
        return 0;
    }
    packing();
    rounding_modes();
    q2_bytes();
    std::mt19937 rng(215);
    for (const auto& c:q::codecs) if (int8_codec(c)) projection(c,rng);
    std::cout << "INT8 projection tests passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
