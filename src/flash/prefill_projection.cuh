#pragma once

// FP32 projections that bypass Dense. Keep the original 16 partial dots
// and the separate multiply and add used by dot_rows.
namespace prefill_projection {

// A lane decodes four adjacent Q4_K or Q5_K coefficients. Both planes
// share one scale and one offset per 32 columns.
template<Code code>
__device__ __forceinline__ float4 affine(const Byte* row,int col) {
    constexpr bool high=code==Code::Q5;
    constexpr int bytes=high ? 176 : 144;
    const auto* p=row+col/256*bytes;
    const int g=col/32%8,j=col%32;
    const auto* s=p+4;
    const float gain=scale(p)*(g<4 ? s[g]&63 : (s[g+4]&15)+16*(s[g-4]>>6));
    const float offset=scale(p+2)*(g<4 ? s[g+4]&63 : (s[g+4]>>4)+16*(s[g]>>6));
    const auto* q=p+bytes-128+32*(g/2)+j;
    unsigned bits=(*reinterpret_cast<const unsigned*>(q)>>(4*(g%2)))&0x0f0f0f0fu;
    if constexpr (high)
        bits|=((*reinterpret_cast<const unsigned*>(p+16+j)>>g)&0x01010101u)<<4;
    auto value=[&](int i) { return __fmul_rn(gain,float((bits>>(8*i))&255))-offset; };
    return make_float4(value(0),value(1),value(2),value(3));
}

template<Code code>
__global__ void expand_affine(Matrix m,int first,float4* panel) {
    const int row=blockIdx.y,i=blockIdx.x*64+threadIdx.x;
    panel[row*(m.cols/4)+i]=affine<code>(m.weights+(first+row)*m.stride,4*i);
}

template<Code code>
__device__ __forceinline__ float4 weights(const Byte* row,int col) {
    if constexpr (code==Code::Q5) return affine<code>(row,col);
    else {
        const auto p=*reinterpret_cast<const uint2*>(row+2*col);
        return make_float4(__uint_as_float(p.x<<16),__uint_as_float(p.x&0xffff0000u),
                           __uint_as_float(p.y<<16),__uint_as_float(p.y&0xffff0000u));
    }
}

// A warp transposes four rows as it brings them into shared memory.
// A half warp then owns eight output channels for eight tokens.
__device__ __forceinline__ void stage(float4* dst,const float4 (&v)[4],int col) {
    dst[panel_col(col)]   =make_float4(v[0].x,v[1].x,v[2].x,v[3].x);
    dst[panel_col(col+1)]=make_float4(v[0].y,v[1].y,v[2].y,v[3].y);
    dst[panel_col(col+2)]=make_float4(v[0].z,v[1].z,v[2].z,v[3].z);
    dst[panel_col(col+3)]=make_float4(v[0].w,v[1].w,v[2].w,v[3].w);
}

template<Code code,int cols,int rows>
__global__ void __launch_bounds__(rows*8,2) tile(
        Matrix m,const float4* __restrict__ x,float* __restrict__ y,int n,int pitch) {
    static_assert(cols%128==0 && (rows==16 || rows==32));
    __shared__ float4 input[8][128],weight[rows/4][128];
    const int tid=threadIdx.x,warp=tid/32,lane=tid%16,col=4*(tid%32);
    const int first=blockIdx.y*32,channel=blockIdx.x*rows;
    const int token=tid/16%4*8,row=tid/64*8;
    float sum[8][8]{};
    #pragma unroll 1
    for (int base=0;base<cols;base+=128) {
        float4 w[4],a[32/rows][4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            w[j]=weights<code>(m.weights+(channel+4*warp+j)*m.stride,base+col);
            #pragma unroll
            for (int i=0;i<32/rows;++i) {
                const int t=min(first+i*rows+4*warp+j,n-1);
                a[i][j]=x[t*(cols/4)+(base+col)/4];
            }
        }
        if (base) __syncthreads();
        stage(weight[warp],w,col);
        #pragma unroll
        for (int i=0;i<32/rows;++i) stage(input[i*(rows/4)+warp],a[i],col);
        __syncthreads();
        #pragma unroll 2
        for (int step=0;step<128;step+=16) {
            const int k=panel_col(step+lane);
            const auto p=weight[row/4][k],q=weight[row/4+1][k];
            const float b[]={p.x,p.y,p.z,p.w,q.x,q.y,q.z,q.w};
            #pragma unroll
            for (int i=0;i<8;i+=4) {
                const auto v=input[(token+i)/4][k];
                const float u[]={v.x,v.y,v.z,v.w};
                #pragma unroll
                for (int r=0;r<4;++r) {
                    #pragma unroll
                    for (int j=0;j<8;++j) sum[i+r][j]+=__fmul_rn(b[j],u[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<8;i+=2) {
        float dots[16];
        #pragma unroll
        for (int j=0;j<16;++j) dots[j]=sum[i+j/8][j%8];
        const float v=reduce_scatter(dots,lane);
        const int t=first+token+i+lane/8;
        if (t<n) y[t*pitch+channel+row+lane%8]=v;
    }
}

// The four HC injection rows share the same 10,240 inputs. Each packed
// vector gives eight successive even or odd terms of a 16-lane dot.
template<bool packed>
__global__ void injection(const BF* w,const float* x,float* y,int n,int pitch) {
    const int t=blockIdx.x*8+threadIdx.x/16,lane=threadIdx.x%16;
    const auto mask=__ballot_sync(0xffffffffu,t<n);
    if (t>=n) return;
    float sum[streams]{};
    #pragma unroll 1
    for (int k=0;k<stack;k+=256) {
        float a[16];
        #pragma unroll
        for (int i=0;i<16;++i) a[i]=x[t*stack+k+lane+i*16];
        #pragma unroll
        for (int r=0;r<streams;++r) {
            const auto* p=w+r*stack+k;
            uint4 v[2];
            if constexpr (packed) {
                v[0]=reinterpret_cast<const uint4*>(p)[lane];
                v[1]=reinterpret_cast<const uint4*>(p)[lane+16];
            }
            #pragma unroll
            for (int i=0;i<16;++i) {
                const float b=packed ? cuda::detail::value(reinterpret_cast<const BF*>(&v[i%2]),i/2)
                                     : cuda::detail::value(p,lane+16*i);
                sum[r]+=__fmul_rn(b,a[i]);
            }
        }
    }
    #pragma unroll
    for (int r=0;r<streams;++r) {
        #pragma unroll
        for (int d=8;d;d/=2) sum[r]+=__shfl_down_sync(mask,sum[r],d,16);
        if (!lane) y[t*pitch+r]=sum[r];
    }
}

bool run(cudaStream_t s,Matrix m,const float* x,float* y,int n,int pitch) {
    if (!pitch) pitch=m.out;
    if (m.cols==stack && m.out==streams && (m.code==Code::BF16x8 || m.code==Code::BF16)) {
        const auto op=m.code==Code::BF16x8 ? injection<true> : injection<false>;
        op<<<(n+7)/8,128,0,s>>>(reinterpret_cast<const BF*>(m.weights),x,y,n,pitch);
        return true;
    }
    if (reinterpret_cast<std::uintptr_t>(x)%16 || reinterpret_cast<std::uintptr_t>(m.weights)%8) return false;
    const auto* input=reinterpret_cast<const float4*>(x);
    const int batches=(n+31)/32;
    if (m.code==Code::BF16 && m.cols==width && m.out==48)
        tile<Code::BF16,width,16><<<dim3(3,batches),128,0,s>>>(m,input,y,n,pitch);
    else if (m.code==Code::BF16 && m.cols==width && m.out==512)
        tile<Code::BF16,width,32><<<dim3(16,batches),256,0,s>>>(m,input,y,n,pitch);
    else if (m.code==Code::Q5 && m.cols==6144 && m.out==width)
        tile<Code::Q5,6144,32><<<dim3(width/32,batches),256,0,s>>>(m,input,y,n,pitch);
    else return false;
    return true;
}

} // namespace prefill_projection
