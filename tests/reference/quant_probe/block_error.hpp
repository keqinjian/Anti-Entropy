#pragma once
#include "fixture.hpp"
#include <optional>

namespace quant_probe {
inline constexpr int block_width=256;
inline constexpr double block_u=std::numeric_limits<float>::epsilon()/2.0;
inline constexpr int block_depth=block_width/32+5;
inline constexpr double block_gamma=block_depth*block_u/(1-block_depth*block_u);

// Coordinate order follows input row, physical expert bank, logical row, block.
struct BlockCoordinate {
    int input, bank_row, block;
    bool operator==(const BlockCoordinate&) const = default;
};
inline std::ostream& operator<<(std::ostream& out,const BlockCoordinate& c) {
    return out<<'('<<c.input<<','<<expert_ids[c.bank_row/rows]<<','<<c.bank_row%rows<<','<<c.block<<')';
}
struct BlockErrors {
    double max_abs=0,squared_error=0,squared_ref=0;
    std::size_t count=0;
    struct Failure { BlockCoordinate where; double actual,reference,limit; };
    std::optional<Failure> first;

    void add(double actual,double reference,double limit,BlockCoordinate where) {
        const bool finite=std::isfinite(actual) && std::isfinite(reference) && std::isfinite(limit);
        const double error=finite ? std::abs(actual-reference) : std::numeric_limits<double>::infinity();
        max_abs=std::max(max_abs,error);
        squared_error+=error*error;
        if (std::isfinite(reference)) squared_ref+=reference*reference;
        if (!first && (!finite || error>limit)) first=Failure{where,actual,reference,limit};
        ++count;
    }
    double relative_l2() const {
        if (!std::isfinite(squared_error)) return std::numeric_limits<double>::infinity();
        return squared_ref ? std::sqrt(squared_error/squared_ref) :
            squared_error ? std::numeric_limits<double>::infinity() : 0;
    }
    void report(Format f,std::string_view stage) const {
        std::cout<<name(f)<<" block_dot "<<stage<<" count="<<count<<" max_abs="<<max_abs
                 <<" relative_L2="<<relative_l2()<<" first_over_limit=";
        if (first) std::cout<<first->where<<" expected="<<first->reference<<" actual="<<first->actual
                            <<" limit="<<first->limit;
        else std::cout<<"none";
        std::cout<<'\n';
    }
};
struct BlockComparison {
    BlockErrors decoder, accumulation;
    void add(const float* logical,const float* actual,const float* input,BlockCoordinate where) {
        const auto want=dot(logical,input,block_width);
        const auto got=dot(actual,input,block_width);
        // Same exact-input FP64 dot before and after unpacking: no FP32
        // reduction in the decoder comparison. The second comparison uses
        // the same decoded values for both accumulation methods.
        decoder.add(got.sum,want.sum,0,where);
        accumulation.add(got.warp,got.sum,block_gamma*got.magnitude,where);
    }
};

// Integer state and binary fractions keep the input sequence independent
// of library random distributions. Zero is an ordinary valid seed.
inline std::vector<float> block_inputs(std::uint32_t seed) {
    std::vector<float> inputs(8*cols);
    for (int i=0;i<cols;++i) {
        inputs[cols+i]=1;
        inputs[2*cols+i]=i%2 ? -1 : 1;
    }
    for (std::size_t i=3*cols;i<inputs.size();++i) {
        seed=1664525u*seed+1013904223u;
        inputs[i]=float(int(seed>>16)-32768)/32768;
    }
    return inputs;
}

inline void block_probe(Format f,const Fixture& fixture,const std::vector<float>& decoded,std::uint32_t seed) {
    auto input=block_inputs(seed);
    BlockComparison result;
    for (int t=0;t<8;++t)
        for (int r=0;r<slots*rows;++r)
            for (int b=0;b<cols/block_width;++b) {
                const int offset=r*cols+b*block_width;
                result.add(fixture.decoded.data()+offset,decoded.data()+offset,
                           input.data()+t*cols+b*block_width,{t,r,b});
            }
    result.decoder.report(f,"decoder");
    result.accumulation.report(f,"accumulation");
    require(!result.decoder.first && !result.accumulation.first,"block dot outside contract");
}

inline void hand_check(Format f,void (*decode)(const Byte*,float*)) {
    std::vector<Byte> packed(bytes(f));
    std::array<float,block_width> logical{},actual{},input{};
    input[0]=2; input[1]=-1; input[2]=4;
    // Key zero has four magnitudes of 1 (IQ3_S) or 4 (IQ3_XXS).
    // Unit half scale, all gain/sign bits zero => every logical weight is 1.
    put16(packed.data(),0x3c00);
    logical.fill(1);
    decode(packed.data(),actual.data());
    BlockComparison example;
    example.add(logical.data(),actual.data(),input.data(),{0,0,0});
    require(dot(actual.data(),input.data(),block_width).sum==5 && !example.decoder.first &&
            !example.accumulation.first,"hand-computable block must have dot 5");
    // Introduce a single sign-bit change in the next block. IQ3_XXS also
    // flips the parity sign at index 7, whose input is deliberately zero.
    packed[layout(f).mutation]^=1;
    decode(packed.data(),actual.data());
    example.add(logical.data(),actual.data(),input.data(),{0,0,1});
    require(example.decoder.first && example.decoder.first->where==BlockCoordinate{0,0,1} &&
            example.decoder.first->actual==1 && example.decoder.first->reference==5 &&
            !example.accumulation.first,"block sign mutation must localize decoder, not reduction");
    example.decoder.report(f,"hand_mutation");
    // Zero scale with nonzero signs and inputs must still yield zero.
    put16(packed.data(),0);
    logical.fill(0);
    decode(packed.data(),actual.data());
    BlockComparison zero;
    zero.add(logical.data(),actual.data(),input.data(),{0,0,0});
    require(!zero.decoder.first && !zero.accumulation.first && zero.decoder.relative_l2()==0 &&
            zero.accumulation.relative_l2()==0,"zero-scale dot must be zero");
}

inline void block_metric_check() {
    const BlockCoordinate c{0,0,0};
    BlockErrors zero;
    zero.add(0,0,0,c);
    require(!zero.first && zero.relative_l2()==0,"zero norm and zero error");
    zero.add(1,0,0,c);
    require(zero.first && std::isinf(zero.relative_l2()),"zero norm and nonzero error");
    // Exactly-on-limit is acceptable; the following sample is the first
    // exceeding it even when later samples have larger errors.
    BlockErrors bound;
    bound.add(1.5,1,0.5,c);
    bound.add(2,1,0.5,{0,0,1});
    bound.add(8,1,0.5,{0,0,2});
    require(bound.first && bound.first->where==BlockCoordinate{0,0,1} && bound.max_abs==7,
            "incorrect first threshold coordinate or maximum");
    require(block_inputs(4721)[3*cols]==-28463.0f/32768,"unexpected seeded input sequence");
    BlockErrors nonfinite;
    nonfinite.add(std::numeric_limits<double>::quiet_NaN(),0,0,c);
    require(nonfinite.first && std::isinf(nonfinite.max_abs) && std::isinf(nonfinite.relative_l2()),
            "nonfinite dot must not pass");
    BlockErrors bad_limit;
    bad_limit.add(1,1,std::numeric_limits<double>::infinity(),c);
    require(bad_limit.first && std::isinf(bad_limit.relative_l2()),"nonfinite limit must not pass");
    BlockErrors bad_reference;
    bad_reference.add(0,std::numeric_limits<double>::infinity(),0,c);
    require(bad_reference.first && std::isinf(bad_reference.relative_l2()),"nonfinite reference must not pass");
}
} // namespace quant_probe
