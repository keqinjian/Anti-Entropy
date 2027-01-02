#pragma once

// Eight adjacent Gate rows and eight Up rows fit in 14,080 bytes. Move
// them in aligned stripes rather than gathering individual GGUF fields
// from global memory. All four warps use the same IQ3_S alphabet.
struct VerifyStripe {
    alignas(16) IQ3S rows[2][64];
    unsigned grid[512];

    __device__ static __forceinline__ VerifyStripe& storage() {
        __shared__ VerifyStripe stripe;
        return stripe;
    }

    __device__ __forceinline__ void fetch(const IQ3S* gate,const IQ3S* up) {
        constexpr int vectors=64*sizeof(IQ3S)/16;
        const int t=32*threadIdx.y+threadIdx.x;
        #pragma unroll
        for (int i=0;i<vectors;i+=128) if (i+t<vectors) {
            q6x4::copy16(reinterpret_cast<int4*>(rows[0])+i+t,
                         reinterpret_cast<const int4*>(gate)+i+t);
            q6x4::copy16(reinterpret_cast<int4*>(rows[1])+i+t,
                         reinterpret_cast<const int4*>(up)+i+t);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for (int i=0;i<512;i+=128) grid[t+i]=__ldg(iq_grid.iq3s+t+i);
        q6x4::wait_tile();
    }

    // A warp owns 2 projections x 2 channels x 8 blocks. Keep one
    // header per lane and broadcast the selected half with one shuffle.
    __device__ __forceinline__ uint2 header() const {
        const int lane=threadIdx.x;
        const auto& b=rows[lane/16][16*threadIdx.y+lane%16];
        const auto* scale=reinterpret_cast<const unsigned short*>(b.scales);
        const auto d=__half_as_ushort(b.d);
        return make_uint2(d|(unsigned(scale[0])<<16),d|(unsigned(scale[1])<<16));
    }

    __device__ __forceinline__ float4 read(int projection,int k,int h,uint2 headers) const {
        const int lane=threadIdx.x;
        const auto& b=rows[projection][16*threadIdx.y+k];
        const int g=4*h+lane/8, q=lane%8;
        const unsigned key=b.qs[32*h+lane]+256*((b.qh[g]>>q)&1);
        const unsigned bits=grid[key];
        const unsigned signs=b.signs[16*h+lane/2]>>(4*(lane%2));
        const unsigned sign=((signs&15)*0x10204080u & 0x80808080u)>>7;
        const unsigned biased=((bits|0x80808080u)^(sign*255u))+sign;
        const unsigned header=__shfl_sync(~0u,h?headers.y:headers.x,16*projection+k);
        const float d=__half2float(__ushort_as_half(static_cast<unsigned short>(header)));
        return decode_quartet(biased,d*(1+2*int((header>>(16+4*(lane/8)))&15)));
    }
};
