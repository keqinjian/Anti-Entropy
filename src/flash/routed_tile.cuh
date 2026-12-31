#pragma once

// The device directory holds all 32-row groups, then 16s, then 1..8s.
// Combine adjacent tails of the same expert, which contain at most 15
// rows between them. Every pick uses the same arithmetic regardless of
// the order in which the device router appended its rows.
template<int rows>
__device__ __forceinline__ const Route* group_at(const Route* routes,GroupShape shape,bool split,int& valid) {
    int i=blockIdx.y;
    valid=rows;
    if constexpr (rows==32) return i<shape.wide ? routes+4*i : nullptr;
    routes+=4*shape.wide;
    if constexpr (rows==16) {
        if (i<shape.half) return routes+2*i;
        i-=shape.half;
    }
    routes+=2*shape.half;
    if constexpr (rows==16) if (split) {
        // A tail has at most two descriptors. Of the two starts at 2i
        // and 2i+1, at most one can own a pair, including odd starts.
        i*=2;
        if (i+1>=shape.tail) return nullptr;
        const Route* r=routes+i;
        if (r[0].slot!=r[1].slot) {
            if (i+2>=shape.tail || r[1].slot!=r[2].slot) return nullptr;
            ++r;
        }
        valid=8+r[1].count;
        return r;
    }
    if (i>=shape.tail) return nullptr;
    const Route* r=routes+i;
    if (i && r[-1].slot==r->slot) return nullptr;
    valid=r->count;
    if (i+1<shape.tail && r[1].slot==r->slot) {
        if constexpr (rows==8) return nullptr;
        valid+=r[1].count;
    }
    return r;
}

// Keep adjacent columns in distinct shared banks both when transposing
// four decoded values at a time and when reading consecutive lanes.
__device__ __forceinline__ int panel_col(int k) {
    return k^((k>>3)&3);
}

// IQ2 and IQ3 use one four-entry codebook fragment. A pair of IQ4
// bytes holds two adjacent columns plus their partners 16 columns on.
template<Code code>
__device__ __forceinline__ void decode4(const Tables& t,const Byte* p,int k,float (&a)[4]) {
    if constexpr (code==Code::IQ4_NL || code==Code::IQ4_XS) {
        float d;
        if constexpr (code==Code::IQ4_NL) {
            p+=k/32*18;
            d=scale(p);
            p+=2;
        } else {
            p+=k/256*136;
            const int g=k%256/32;
            d=scale(p)*(nibble(p+4,g)+16*((p[2+g/4]>>(g%4*2))&3)-32);
            p+=8+16*g;
        }
        const int own=__ldg(t.iq4+(threadIdx.x&15));
        const unsigned bits=*reinterpret_cast<const unsigned short*>(p+k%16);
        #pragma unroll
        for (int i=0;i<4;++i)
            a[i]=d*__shfl_sync(0xffffffffu,own,(bits>>(4*i))&15,16);
    } else if constexpr (code==Code::Q2) {
        p+=k/64*18;
        const int bits=p[2+k%64/4];
        #pragma unroll
        for (int i=0;i<4;++i)
            a[i]=scale(p)*(((bits>>(2*i))&3)-1);
    } else {
        float d;
        unsigned signs;
        const auto word=iq_word<code>(t,p+k/256*block_bytes<code>,k%256,d,signs);
        #pragma unroll
        for (int i=0;i<4;++i)
            a[i]=signed_value(d*((word>>(8*i))&255),signs,i);
    }
}

// Halve both the remaining columns and the reduction distance at each
// step. Lane j finishes dot j with the original 8, 4, 2, 1 addition tree.
template<int step=8>
__device__ __forceinline__ float reduce_scatter(float (&v)[16],int lane) {
    #pragma unroll
    for (int j=0;j<step;++j) {
        const float a=v[j],b=v[step+j];
        const float keep=(lane&step) ? b : a,send=(lane&step) ? a : b;
        v[j]=keep+__shfl_xor_sync(0xffffffffu,send,step,16);
    }
    if constexpr (step==1) return v[0];
    else return reduce_scatter<step/2>(v,lane);
}

// Each block stages 128 columns for 32 channels. A half warp computes
// 8 x 8 dot products, or 4 x 8 for the 1..8-token tail. The weights and
// activations are each decoded or gathered once for the entire block.
template<Code code,bool scatter,int tokens,bool packed=false>
__global__ void __launch_bounds__(256,2) routed_tile(
        const Tables* __restrict__ tables,const float* __restrict__ x,float* __restrict__ y,
        const Route* __restrict__ routes,int offset,const GroupShape* shape) {
    static_assert(group_rows==8 && (tokens==32 || tokens==16 || tokens==8));
    const Route* group;
    int valid=tokens;
    if (shape) {
        group=group_at<tokens>(routes,*shape,true,valid);
        if (!group) return;
    } else {
        group=routes+blockIdx.y*(tokens/group_rows);
        if constexpr (tokens==8) valid=group->count;
    }
    constexpr int cols=scatter ? hidden : width, pitch=scatter ? width : hidden;
    constexpr int block=code==Code::Q2 ? 64 : code==Code::IQ4_NL ? 32 : 256;
    constexpr int stride=cols/block*block_bytes<code>;
    constexpr bool split=code==Code::IQ4_NL || code==Code::IQ4_XS;
    __shared__ float4 input[tokens/4][128], weight[8][128];
    constexpr int threads=tokens==32 ? 256 : 128;
    const int tid=threadIdx.x&(threads-1),lane=tid&15;
    constexpr int chunk=tokens==8 ? 4 : 8;
    // In a tail put each quartet on two whole warps. All warps decode
    // weights, but only the ones owning live tokens need to accumulate.
    const int first=tokens==8 ? tid/64*4 : tid/16%(tokens/chunk)*chunk;
    const int row=tokens==8 ? tid/16%4*8 : tid/16/(tokens/chunk)*8;
    const auto* w=group->slot+offset+blockIdx.x*32*stride;
#ifdef AE_FLASH_IQ_PAIRS
    // A singleton or pair cannot amortize a shared 32-channel panel.
    // Keep the launch and routing, but let each quartet read the packed
    // slot directly and finish one channel with the same reduction tree.
    if constexpr (packed && tokens==8) {
        if (valid<=2) {
            const auto* vectors=reinterpret_cast<const float4*>(x);
            if constexpr (scatter) {
                if (valid==1) down_row<1,true>(tables,*group,offset,vectors,y);
                else down_row<2,true>(tables,*group,offset,vectors,y);
            } else {
                if (valid==1) strip_dot<code,1,false,true>(tables,*group,vectors,y,offset);
                else strip_dot<code,2,false,true>(tables,*group,vectors,y,offset);
            }
            return;
        }
    }
#endif
    const int part=tid/32,col=tid%32*4;
    float sum[chunk][8]{};
    #pragma unroll 1
    for (int base=0;base<cols;base+=128) {
        if (base) __syncthreads();
        if (tokens!=8 || 4*part<valid) {
            // Swap token and column axes while loading the aligned FP32 rows.
            float4 a[4];
            #pragma unroll
            for (int l=0;l<4;++l) {
                const int i=4*part+l;
                const int index=tokens!=32 && i>=valid ? 0 :
                    scatter ? group->first+i : group[i/8].pick[i%8]/active;
                a[l]=*reinterpret_cast<const float4*>(x+index*cols+base+col);
            }
            input[part][panel_col(col)]=make_float4(a[0].x,a[1].x,a[2].x,a[3].x);
            input[part][panel_col(col+1)]=make_float4(a[0].y,a[1].y,a[2].y,a[3].y);
            input[part][panel_col(col+2)]=make_float4(a[0].z,a[1].z,a[2].z,a[3].z);
            input[part][panel_col(col+3)]=make_float4(a[0].w,a[1].w,a[2].w,a[3].w);
        }

        #pragma unroll
        for (int p=0;p<8;p+=threads/32) {
            const int g=p+part,k=split ? col/32*32+col%32/2 : col;
            float b[4][4];
            #pragma unroll
            for (int l=0;l<4;++l) {
#ifdef AE_FLASH_IQ_PAIRS
                if constexpr (packed && code==Code::IQ4_NL)
                    packet_decode(*tables,w,g*4+l,base+k,b[l]);
                else if constexpr (packed)
                    strip_decode<code>(*tables,w,g*4+l,base+k,b[l]);
                else
#endif
                    decode4<code>(*tables,w+(g*4+l)*stride,base+k,b[l]);
            }
            #pragma unroll
            for (int j=0;j<4;++j) {
                const int pos=split ? k+j/2+(j%2)*16 : k+j;
                weight[g][panel_col(pos)]=make_float4(b[0][j],b[1][j],b[2][j],b[3][j]);
            }
        }
        __syncthreads();
        if (tokens==8 && first>=valid) continue;
#if __CUDA_ARCH__ == 890
        // Ada can keep all eight steps live for full groups. Expanding
        // 16-token IQ gate tiles too spills their accumulators.
        constexpr int unroll=tokens==32 || (scatter && tokens==16) ? 8 : 2;
#else
        constexpr int unroll=2;
#endif
        #pragma unroll unroll
        for (int step=0;step<128;step+=16) {
            const int k=panel_col(step+lane);
            const auto v=weight[row/4][k],z=weight[row/4+1][k];
            const float b[]={v.x,v.y,v.z,v.w,z.x,z.y,z.z,z.w};
            #pragma unroll
            for (int i=0;i<chunk;i+=4) {
                const auto q=input[(first+i)/4][k];
                const float u[]={q.x,q.y,q.z,q.w};
                #pragma unroll
                for (int l=0;l<4;++l) {
                    #pragma unroll
                    for (int j=0;j<8;++j)
                        sum[i+l][j]+=__fmul_rn(b[j],u[l]);
                }
            }
        }
    }
    if (tokens==8 && first>=valid) return;
    #pragma unroll
    for (int i=0;i<chunk;i+=2) {
        float dots[16];
        #pragma unroll
        for (int j=0;j<16;++j) dots[j]=sum[i+j/8][j%8];
        const float v=reduce_scatter(dots,lane);
        const int index=first+i+lane/8;
        if (tokens==32 || index<valid) {
            const auto& r=group[index/8];
            const int dest=scatter ? r.pick[index%8] : group->first+index;
            y[dest*pitch+blockIdx.x*32+row+lane%8]=scatter ? __fmul_rn(r.gain[index%8],v) : v;
        }
    }
}
