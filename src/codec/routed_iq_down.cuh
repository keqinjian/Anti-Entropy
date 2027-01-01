#pragma once

// Each 512-input row starts on a 16-byte boundary. Q4_K has 144-byte
// blocks, IQ4_XS has 136: its second header starts eight bytes into a
// vector. Both layouts fit one header and 64 code bytes in five vectors.
template<class Bank>
inline constexpr bool stage_down=std::is_same_v<Bank,Q4> || std::is_same_v<Bank,IQ4XS>;

template<class Bank,int N>
struct IQDownTile {
    // Slots 1..5 hold the low half. Slots 6..10 hold the high half,
    // with a fresh header in slot 0 while the next block overwrites 1..5.
    int4 vectors[8][8][11];
    float sums[std::is_same_v<Bank,Q4> ? 2*N : 1][8];

    template<int limbs>
    __device__ __forceinline__ void stage(const Bank* rows,int sb,int h,int group,int q) {
        const auto* src=reinterpret_cast<const int4*>(rows+2*group)+sb*(sizeof(Bank)/16);
        auto* dst=vectors[threadIdx.y][group];
        stream_weight<limbs>(dst+1+5*h+q,src+4*h+q);
        if (!q) stream_weight<limbs>(dst+5+5*h,src+4*h+4);
        if (h && q==1) stream_weight<limbs>(dst,src);
    }

    __device__ __forceinline__ const Bank& view(int row,int sb,int slot) const {
        const auto* p=reinterpret_cast<const char*>(vectors[threadIdx.y][row]+slot);
        return *reinterpret_cast<const Bank*>(p+sb*(sizeof(Bank)%16));
    }
    __device__ __forceinline__ Group16 decode(int sb,int h,int g,int group,int q,int k) const {
        // The upper half starts four vectors into the original block.
        return {iq_codes(view(group,sb,1+h),g,q+4*k),
                iq_scale(view(2*q,sb,1-h),g),iq_scale(view(2*q+1,sb,1-h),g)};
    }
};

template<class Bank,int N>
using GroupStage=std::conditional_t<stage_down<Bank>,IQDownTile<Bank,N>,HalfTile>;
