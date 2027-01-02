#pragma once

// Each warp owns eight weight rows. Fetch one aligned window per 256 values,
// reusing it for both activation halves. The last window ends at the row edge.
template<class Bank>
struct Fragments {
    static constexpr bool xxs=std::is_same_v<Bank,IQ3XXS>;
    static constexpr int vectors=xxs ? 7 : 8, pitch=sizeof(Bank)*8/16;
    int4 rows[8][8][9];
    unsigned magnitudes[xxs ? 256 : 512];

    __device__ static __forceinline__ int first(int sb) {
        return min(int(sizeof(Bank))*sb/16,pitch-vectors);
    }

    __device__ __forceinline__ void fetch(const Bank* w,int sb) {
        const int row=threadIdx.x/4, q=threadIdx.x%4;
        const auto* from=reinterpret_cast<const int4*>(w+8*row)+first(sb);
        auto* to=rows[threadIdx.y][row];
        q6x4::copy16(to+q,from+q);
        if (4+q<vectors) q6x4::copy16(to+4+q,from+4+q);
    }

    __device__ __forceinline__ const Bank& view(int sb,int row) const {
        const auto* p=reinterpret_cast<const char*>(rows[threadIdx.y][row]);
        return *reinterpret_cast<const Bank*>(p+sb*int(sizeof(Bank))-16*first(sb));
    }

    __device__ __forceinline__ unsigned decode(const Bank& b,int g,int p) const {
        unsigned key=b.qs[g*8+p],signs;
        if constexpr (xxs) {
            const unsigned tag=b.tags[2*g]|(unsigned(b.tags[2*g+1])<<16);
            const unsigned bits=(tag>>(7*(p/2)))&127;
            signs=(bits|((__popc(bits)&1u)<<7))>>(4*(p%2));
        } else {
            key+=256*((b.qh[g]>>p)&1);
            signs=b.signs[4*g+p/2]>>(4*(p%2));
        }
        return iq3_signed(magnitudes[key],signs);
    }

    template<int active,int limbs,int N>
    __device__ __forceinline__ void product(const Bank* w,const Codes<limbs>* x,const float* scales,
            const int* ids,int count,int4 (&codes)[limbs][N][16],float (&acc)[N/16][4],float* factors) {
        constexpr bool eight=active==8;
        constexpr int height=eight ? 8 : 16, tiles=active/height;
        const int lane=threadIdx.x,warp=threadIdx.y,group=lane/4,q=lane%4;
        const int row=4*warp+lane/8,col=lane%8;
        const int idx=32*warp+lane;
        if constexpr (xxs) magnitudes[idx]=__ldg(iq_grid.iq3xxs+idx);
        else {
            magnitudes[idx]=__ldg(iq_grid.iq3s+idx);
            magnitudes[idx+256]=__ldg(iq_grid.iq3s+idx+256);
        }
        int base[(active+31)/32];
        #pragma unroll
        for (int i=0;i<active;i+=32) {
            base[i/32]=ids[min(i+row,count-1)]/8*8;
            if (row+i<active && col<2)
                q6x4::copy16(factors+(row+i)*8+((4*col)^(row&4)),scales+base[i/32]+4*col);
        }
        auto queue=[&](int sb,int h) {
            if (!h) fetch(w,sb);
            #pragma unroll
            for (int i=0;i<active;i+=32) if (i+row<active) {
                const auto& input=x[base[i/32]+sb];
                #pragma unroll
                for (int d=0;d<limbs;++d)
                    q6x4::copy16(&codes[d][i+row][h*8+(col^(row%8))],&input.x[d][h*8+col]);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        queue(0,0);
        #pragma unroll 1
        for (int sb=0;sb<8;++sb) {
            Dot16<eight> dots[limbs][tiles];
            q6x4::wait_tile();
            queue(sb,1);
            unsigned gains[2];
            float scale[2];
            #pragma unroll
            for (int j=0;j<2;++j) {
                const auto& b=view(sb,2*q+j);
                if constexpr (xxs) {
                    gains[j]=0;
                    #pragma unroll
                    for (int g=0;g<8;++g) gains[j]|=unsigned(b.tags[2*g+1]>>12)<<(4*g);
                } else {
                    const auto* p=reinterpret_cast<const unsigned short*>(b.scales);
                    gains[j]=p[0]|(unsigned(p[1])<<16);
                }
                scale[j]=block_gain(b);
            }
            #pragma unroll
            for (int h=0;h<2;++h) {
                // All eight B fragments leave shared memory before the
                // next fetch. The second wait also retires the first A half.
                uint2 bits[4];
                const auto& b=view(sb,group);
                #pragma unroll
                for (int j=0;j<4;++j) bits[j]={decode(b,4*h+j,q),decode(b,4*h+j,q+4)};
                if (h) {
                    q6x4::wait_tile();
                    if (sb<7) queue(sb+1,0);
                }
                #pragma unroll
                for (int j=0;j<4;++j) {
                    const int shift=4*(4*h+j);
                    const int even=1+2*int((gains[0]>>shift)&15);
                    const int odd=1+2*int((gains[1]>>shift)&15);
                    const Group16 u{bits[j].x,even,odd},v{bits[j].y,even,odd};
                    const int p=(8*h+2*j+(lane/height)%2)^(lane%8);
                    #pragma unroll
                    for (int d=0;d<limbs;++d) {
                        #pragma unroll
                        for (int i=0;i<tiles;++i) {
                            const auto a=fragments<eight>(&codes[d][lane%height+height*i][p]);
                            dots[d][i].add32(a,u,v);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i=0;i<tiles;++i) {
                #pragma unroll
                for (int j=0;j<height/4;++j) {
                    float v=dots[limbs-1][i].value(j);
                    #pragma unroll
                    for (int d=limbs-2;d>=0;--d) v=fmaf(v,inverse_radix,dots[d][i].value(j));
                    const int token=group+16*i+8*(j/2);
                    const float a=factors[token*8+(sb^(group&4))];
                    acc[i][j]=fmaf(v,scale[j%2]*a,acc[i][j]);
                }
            }
        }
    }
};
