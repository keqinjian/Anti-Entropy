#include "codec/matrix_path.cuh"
#include "planner/device_caps.hpp"
#include <iostream>

using namespace ae::cuda;

constexpr bool mixed_panel_policy() {
    // Native mixed-file formats plus the losslessly lifted IQ3 representation.
    constexpr Encoding formats[]{Encoding::IQ3_S,Encoding::IQ3_XXS,Encoding::IQ4_XS,Encoding::Q4_K,Encoding::IQ3_P};
    constexpr ExpertPolicy ampere{86,true};
    constexpr ExpertPolicy turing{75,false,false,0,0,true};
    constexpr ExpertPolicy fallback{75,false};
    // Generic SM80+ arithmetic eligibility is also used by Hopper and Blackwell.
    // The actual compiled instruction capability is a separate runtime gate.
    constexpr ExpertPolicy hopper{90,true},hopper_fallback{90,false};
    constexpr ExpertPolicy bw100{100,true},bw103{103,true},bw120{120,true},bw121{121,true};
    constexpr ExpertPolicy bw_fallback{120,false};
    for (auto gate:formats) for (auto up:formats) for (auto down:formats) {
        // Do not infer Down eligibility from Gate; IQ3_XXS is supported
        // by the Gate/Up kernels but not by the mixed Down digit kernels.
        const bool eligible=gate==up &&
            (gate==Encoding::IQ3_S || gate==Encoding::IQ3_XXS || gate==Encoding::IQ3_P) &&
            down!=Encoding::IQ3_XXS;
        if (mixed_iq_panel(gate,up,down)!=eligible) return false;
        for (auto device:{ampere,turing,fallback,hopper,hopper_fallback,bw100,bw103,bw120,bw121,bw_fallback}) for (int n:{1,255,256,511,512,1024,2048,4096,4097}) {
            for (auto requested:{RoutedMath::fp32,RoutedMath::i8x2,RoutedMath::i8x3}) {
                const auto selected=device.select(requested,gate,n);
                const auto effective=effective_expert_math(selected,true,gate,up,down);
                if (effective!=(eligible?selected:RoutedMath::fp32)) return false;
                if (effective_expert_math(selected,false,gate,up,down)!=selected) return false;
                if (requested==RoutedMath::fp32 && effective!=RoutedMath::fp32) return false;
            }
        }
    }
    for (auto device:{hopper,bw100,bw103,bw120,bw121}) {
        if (device.select(RoutedMath::i8x2,Encoding::IQ3_S,512)!=RoutedMath::i8x3 ||
            device.select(RoutedMath::i8x3,Encoding::Q6_K,2048)!=RoutedMath::i8x3 ||
            device.select(RoutedMath::fp32,Encoding::Q6_K,2048)!=RoutedMath::fp32) return false;
    }
    for (auto device:{hopper_fallback,bw_fallback})
        if (device.select(RoutedMath::i8x2,Encoding::IQ3_S,2048)!=RoutedMath::fp32) return false;
    // Positive controls: the incompatible triples really were eligible
    // for digit arithmetic on Gate alone before the whole-bank check.
    const auto selected=turing.select(RoutedMath::i8x2,Encoding::IQ3_S,2048);
    return selected==RoutedMath::i8x2 &&
        effective_expert_math(selected,true,Encoding::IQ3_S,Encoding::IQ3_XXS,Encoding::IQ4_XS)==RoutedMath::fp32 &&
        effective_expert_math(selected,true,Encoding::IQ3_S,Encoding::IQ3_S,Encoding::IQ3_XXS)==RoutedMath::fp32 &&
        effective_expert_math(selected,true,Encoding::IQ3_S,Encoding::IQ3_S,Encoding::Q4_K)==selected &&
        effective_expert_math(RoutedMath::i8x3,false,Encoding::Q6_K,Encoding::Q6_K,Encoding::Q6_K)==RoutedMath::i8x3;
}

static_assert(ae::supports_matmul_mode(60,ae::MatmulMode::strict));
static_assert(ae::supports_matmul_mode(61,ae::MatmulMode::strict));
static_assert(!ae::supports_matmul_mode(60,ae::MatmulMode::fast));
static_assert(!ae::supports_matmul_mode(61,ae::MatmulMode::staged));
static_assert(ae::supports_matmul_mode(70,ae::MatmulMode::guarded));
static_assert(ae::supports_matmul_mode(120,ae::MatmulMode::guarded));
constexpr ExpertPolicy p100{60,false}, p40{61,false};
static_assert(p100.select(RoutedMath::i8x2,Encoding::IQ3_S,2048)==RoutedMath::fp32);
static_assert(p40.select(RoutedMath::i8x3,Encoding::Q6_K,2048)==RoutedMath::fp32);
static_assert(mixed_iq_panel(Encoding::IQ3_P,Encoding::IQ3_P,Encoding::IQ4_XS));
static_assert(!mixed_iq_panel(Encoding::IQ3_S,Encoding::IQ3_XXS,Encoding::IQ4_XS));

static bool device_policy() {
    using namespace ae;
    using planner::qwen_boost;
    static_assert(!planner::matrix_caps(61).qwen_boost);
    static_assert(!planner::matrix_caps(89).accepts_helper(70,false));
    // Probe order can differ from both the grant order and the CUDA ordinals.
    Host h{};
    h.devices={{2,70},{9,89},{5,75},{4,61},{3,89}};
    return qwen_boost(h,std::array{5},false)==MatmulMode::staged &&
           qwen_boost(h,std::array{5,2},false)==MatmulMode::guarded &&
           qwen_boost(h,std::array{9,2,3},true)==MatmulMode::staged &&
           !qwen_boost(h,std::array{2,9},true) && !qwen_boost(h,std::array{9,5},true) &&
           !qwen_boost(h,std::array{9,4},false) && !qwen_boost(h,std::array{9,0},false);
}

int main() {
    if (!device_policy()) {
        std::cerr<<"device capability selection mismatch\n";
        return 1;
    }
    if (!mixed_panel_policy()) {
        std::cerr<<"mixed expert arithmetic selection mismatch\n";
        return 1;
    }
}
