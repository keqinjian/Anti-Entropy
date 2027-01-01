#pragma once
#include "codec/encoding.hpp"
#include "codec/policy.hpp"
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ae::cuda {

// A model chooses the arithmetic per layer. The backend resolves it against
// the actual bank, device instructions and number of incoming rows.
enum class RoutedMath { fp32, f16, i8, i8x2, i8x3, i8x4 };

// Mixed expert kernels share the packed Gate/Up activations. Gate and Up
// must agree on their encoding and Down must have a supported projection.
constexpr bool mixed_iq_panel(Encoding gate,Encoding up,Encoding down) {
    return gate==up && (gate==Encoding::IQ3_P || gate==Encoding::IQ3_S || gate==Encoding::IQ3_XXS) &&
        (down==Encoding::IQ3_P || down==Encoding::IQ3_S || down==Encoding::IQ4_XS || down==Encoding::Q4_K);
}

// The device policy can select an IQ arithmetic recipe from Gate alone.
// Apply the whole-bank constraint to both execution and its accounting.
constexpr RoutedMath effective_expert_math(RoutedMath selected,bool mixed,
                                           Encoding gate,Encoding up,Encoding down) {
    return mixed && !mixed_iq_panel(gate,up,down) ? RoutedMath::fp32 : selected;
}

// Bunny records the five row-scaled kernels as IDs 1 through 5. The
// block-scaled arithmetic is chosen by the model, outside calibration.
enum class Q8Kernel { automatic, baseline, mask, pad, split, wide, aligned, block32 };
constexpr const char* q8_name(Q8Kernel kernel) {
    switch (kernel) {
        case Q8Kernel::automatic: return "auto";
        case Q8Kernel::baseline:  return "baseline";
        case Q8Kernel::mask:      return "mask";
        case Q8Kernel::pad:       return "pad";
        case Q8Kernel::split:     return "split";
        case Q8Kernel::wide:      return "wide";
        case Q8Kernel::aligned:   return "aligned";
        case Q8Kernel::block32:   return "block32";
    }
    return "unknown";
}

struct MatrixProfile {
    MatmulMode dense=MatmulMode::strict;
    RoutedMath routed=RoutedMath::fp32;
    int half_min_rows=0;
    bool compressed_q8=false;
    Q8Kernel q8=Q8Kernel::automatic;
};

// SM75 alone is insufficient: TU116/TU117 GTX devices lack tensor cores.
// CUDA exposes no general physical tensor-core count. Until a reliable
// device qualification exists, only accept known tensor-equipped names;
// unknown models and GTX devices retain the FP32 route.
constexpr bool turing_tensor_device(std::string_view name) {
    if (name.substr(0,7)=="NVIDIA ") name.remove_prefix(7);
    const auto matches=[&](std::string_view model) {
        return name.substr(0,model.size())==model &&
               (name.size()==model.size() || name[model.size()]==' ');
    };
    return matches("Tesla T4") || matches("T4") || matches("TITAN RTX") ||
           matches("GeForce RTX 2060") || matches("GeForce RTX 2070") ||
           matches("GeForce RTX 2080") || matches("Quadro RTX 3000") ||
           matches("Quadro RTX 4000") || matches("Quadro RTX 5000") ||
           matches("Quadro RTX 6000") || matches("Quadro RTX 8000");
}

struct ExpertPolicy {
    int sm=0;
    bool integer_mma=false;
    bool compensated_tail=false;
    int volta_min_rows=0;
    int volta_panel_rows=0;
    bool turing_mma=false;

    constexpr RoutedMath select(RoutedMath request,Encoding bank,int n) const {
        // Eight routes per row over 256 experts. At eight routes per expert
        // a short tail can amortize MMA. Spend a third digit in layers that
        // already allow two, leaving the sensitive prefix in FP32.
        const bool native=integer_mma && bank==Encoding::Q6_K;
        if ((native || (compensated_tail && integer_mma && bank==Encoding::Q6x4)) &&
            request==RoutedMath::i8x2 && n>=256 && n<1024) return RoutedMath::i8x3;
        // A resident Volta Q6 tile can use the IQ panel threshold, but
        // keeps all three digits until the normal 1024-row path takes over.
        const bool iq=bank==Encoding::IQ3_S || bank==Encoding::IQ3_P || bank==Encoding::IQ3_XXS;
        const bool turing_iq=sm==75 && turing_mma && n>=512;
        const bool volta_tail=sm==70 && compensated_tail && bank==Encoding::Q6x4 && n<1024;
        if ((iq || volta_tail) && n<=4096 &&
            ((integer_mma && n>=256) || turing_iq || (sm==70 && volta_panel_rows && n>=volta_panel_rows)) &&
            (request==RoutedMath::i8x2 || request==RoutedMath::i8x3))
            return n<=1024 ? RoutedMath::i8x3 : request;
        if (n>4096 || n<512) return RoutedMath::fp32;
        if (sm==70 && volta_min_rows && n>=volta_min_rows && (bank==Encoding::Q6_K || bank==Encoding::Q6x4) &&
            (request==RoutedMath::i8x2 || request==RoutedMath::i8x3)) return request;
        if (native && n>=1024 && (request==RoutedMath::i8x2 || request==RoutedMath::i8x3))
            return request;
        // The single-digit fast profile also supports native Q6_K slots.
        if (bank==Encoding::Q6_K && sm>=70 && request==RoutedMath::i8 && n>=1024)
            return RoutedMath::f16;
        if (bank==Encoding::Q6x4 && integer_mma && (request==RoutedMath::i8 || n>=1024))
            return request;
        return RoutedMath::fp32;
    }
};

// Layout is a property of the prepared weight, not of a particular request.
// Rows can change between calls without reinterpreting a retained panel.
enum class Layout { original, rows, columns, half, pair, q8_digits };

// Padding is private to the projection. Only the encoded activation and
// scale arrays reserve full tiles. The caller always supplies n real rows.
constexpr int q8_padded(int n) { return (n+63)/64*64; }
constexpr std::size_t q8_scratch(int k,int m,int n,bool retained,Q8Kernel kernel=Q8Kernel::automatic) {
    const auto weights=retained ? 0 : std::size_t(k)*m/8*9;
    const int scales=kernel==Q8Kernel::block32 ? k/32 : 1;
    return weights+q8_padded(n)*(3*k+scales*sizeof(float));
}
constexpr Q8Kernel q8_resolve(Q8Kernel requested,int n) {
    if (requested==Q8Kernel::automatic || requested==Q8Kernel::aligned || requested==Q8Kernel::wide)
        return Q8Kernel::wide;
    return n%64 ? requested : Q8Kernel::baseline;
}

struct MatrixPath {
    Layout layout;
    bool retained;
    Q8Kernel q8=Q8Kernel::baseline;
    bool tensor() const { return layout==Layout::half || layout==Layout::pair || layout==Layout::q8_digits; }
};

// Replace an FP32 fallback. An existing QKVZ digit path keeps its arithmetic
// and Bunny plan. Only a digit bank can be passed as retained.
constexpr MatrixPath block_tail(MatrixPath path,Encoding enc,int k,int m,int n,bool digits) {
    if (enc==Encoding::Q8x4 && path.layout==Layout::columns && n>=256 && n<4096 &&
        ((k==2048 && (m==8192 || m==12288)) || (k==4096 && m==2048)))
        return {Layout::q8_digits,digits,Q8Kernel::block32};
    return path;
}
#ifdef AE_LAYER_TIMING
inline thread_local MatrixPath last_projection{};
#endif

// Input and weights share one scratch slab. A native FP16 weight can be
// consumed directly. A temporary weight panel survives all input slices.
struct TensorTile {
    static constexpr int max_tokens = 2048;
    int tokens, channels;
    bool direct;

    static constexpr TensorTile fit(Encoding enc,Layout layout,int k,int m,int n,
                                    bool resident,std::size_t scratch,int limit=max_tokens) {
        const bool pair=layout==Layout::pair;
        const bool direct=resident || (!pair && enc==Encoding::F16);
        const int capacity=int(scratch/(pair?4:2)/k);
        const int tokens=n<limit ? n : limit;
        const int free=(capacity-tokens)/128*128;
        return {tokens,direct || free>=m ? m : free,direct};
    }
};

struct MatrixPolicy {
    MatmulMode mode;
    int sm;
    int half_min_rows=0;
    bool compressed_q8=false;
    Q8Kernel q8=Q8Kernel::aligned;
    bool tune_q8=false;
    int k_min_rows=1024;
    static MatrixPolicy resolve(MatrixProfile,int sm);

    // Sizing is deterministic before the CUDA context exists. At load time
    // Dense qualifies the actual cubin and may bypass the retained view.
    constexpr bool q8_candidate() const { return compressed_q8 && sm>=80; }
    constexpr bool paired_q8() const { return compressed_q8 && sm>=70 && sm<80; }

    constexpr Layout prepare(Encoding enc,int k,int m) const {
        if (enc==Encoding::F32) return Layout::original;
        // K-block projections in the guarded prefix can share the verified
        // Volta half pair. Its two planes replace the FP32 panel byte for byte.
        if (paired_q8() &&
            ((enc==Encoding::Q5_K && k==2048 && m==12288) ||
             (enc==Encoding::Q6_K && ((k==2048 && m==8192) || (k==4096 && m==2048)))))
            return Layout::pair;
        if (enc==Encoding::Q5_K && k==2048 && m==12288 && q8_candidate())
            return Layout::q8_digits;
        if (enc==Encoding::Q8x4 && k==2048 && (m==12288 || m==8192)) {
            if (q8_candidate()) return Layout::q8_digits;
            if (paired_q8()) return Layout::pair;
        }
        if (mode!=MatmulMode::strict && sm>=70 && m>256 && m%4==0 && k%32==0 && k<=8192)
            return mode==MatmulMode::fast ? Layout::half : Layout::pair;
        return sm>=80 && k%32==0 && m%32==0 && m>=512 ? Layout::columns : Layout::rows;
    }

    // One physical panel. A final short panel may use a different layout.
    constexpr std::size_t retained_bytes(Encoding enc,int k,int m) const {
        const auto layout=prepare(enc,k,m);
        const auto count=std::size_t(k)*m;
        if (layout==Layout::q8_digits)
            return count+count/32*sizeof(float)*(enc==Encoding::Q5_K ? 2 : 1);
        return count*(layout==Layout::half ? sizeof(std::uint16_t) : sizeof(float));
    }

    constexpr MatrixPath select(Encoding enc,int k,int m,int n,bool retained) const {
        if (n<32 || m<64) return {Layout::original,false};
        const auto stored=prepare(enc,k,m);
        // The paired GEMM accepts an arbitrary number of real rows. The
        // 64-row tile boundary belongs only to the integer kernels.
        if (stored==Layout::pair && paired_q8()) {
            const int minimum=enc==Encoding::Q8x4 ? 1024 : k_min_rows;
            return n>=minimum && n<=4096 ? MatrixPath{stored,retained} : MatrixPath{Layout::rows,false};
        }
        if (stored==Layout::q8_digits) {
            if (enc==Encoding::Q5_K)
                return n>=256 && n<=4096 ? MatrixPath{stored,retained,Q8Kernel::block32}
                                           : MatrixPath{Layout::columns,false};
            // Only an explicit operator probe may exercise kernels below 1024 rows.
            const bool whole=q8==Q8Kernel::baseline || q8==Q8Kernel::aligned;
            const int minimum=whole || q8==Q8Kernel::automatic ? 1024 : 32;
            if (n<minimum || n>4096 || (whole && n%64))
                return {Layout::columns,false};
            return {stored,retained,q8_resolve(q8,n)};
        }
        if ((stored==Layout::half && (n<half_min_rows || (!retained && enc!=Encoding::F16 && n<128))) ||
            (stored==Layout::pair && n<128))
            return {sm>=80 && m>=512 && m%32==0 ? Layout::columns : Layout::rows,false};
        return {stored,retained};
    }
};
}
