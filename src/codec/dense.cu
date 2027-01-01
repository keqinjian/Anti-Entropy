#include "dense.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#ifdef AE_CUBLAS
#include "backends/qwen_ops.cuh"
#include "codec/bunny_ops.hpp"
#include "tensor.detail.cuh"
#include "dense_panels.cuh"
#include "short_panels.cuh"
#include <cublas_v2.h>
#include <cublasLt.h>
#include "q8_product.cuh"
#include "q8_mixer.cuh"
#include "q6_binary.cuh"
#include <array>
#include <map>
#include <optional>
#endif

namespace ae::cuda {
static int volta_mma_rows(int fallback) {
    static const int rows=[] {
        const char* mode=std::getenv("AE_Q6_VOLTA_MMA");
        const std::string_view option=mode ? mode : "";
        return option=="0" ? 0 : option=="512" ? 512 : option=="1024" ? 1024 : -1;
    }();
    return rows<0 ? fallback : rows;
}

// Freeze layout options before sizing the arena. The same choice governs
// the retained panel, temporary packing and each individual projection.
MatrixPolicy MatrixPolicy::resolve(MatrixProfile profile,int sm) {
    MatrixPolicy p{profile.dense,sm,profile.half_min_rows,profile.compressed_q8};
    if (sm==70 && p.paired_q8() && volta_mma_rows(512)==512) p.k_min_rows=512;
    if (!p.q8_candidate()) return p;
    if (profile.q8!=Q8Kernel::automatic) {
        p.q8=profile.q8;
        return p;
    }
    struct Options { Q8Kernel kernel; bool tune; };
    static const auto settings=[] {
        const char* value=std::getenv("AE_Q8_MATRIX");
        const std::string_view mode=value ? value : "";
        if (mode=="baseline") return Options{Q8Kernel::baseline,false};
        if (mode=="auto") return Options{Q8Kernel::automatic,true};
        return Options{Q8Kernel::aligned,!value};
    }();
    p.q8=settings.kernel;
    p.tune_q8=settings.tune;
    return p;
}

Dense::Dense(cudaStream_t s,bool enabled,int reference,MatrixProfile profile)
    : owned_(enabled?bytes:0),storage_(owned_),stream_(s),reference_(reference) {
    if (enabled) init(profile);
}
Dense::Dense(const Dense& owner,MatrixProfile profile)
    : owned_(0),storage_(owner.storage_),stream_(owner.stream_),reference_(owner.reference_),
      window_panel_(owner.window_panel_) {
    // Precision switches must not change the reduction device on a helper.
    if (owner.enabled()) init(profile);
}

namespace {
__global__ void indexed_rows(const float4* src,float4* dst,const int* index,int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<width) dst[blockIdx.y*width+i]=src[index[blockIdx.y]*width+i];
}
}

void copy_rows(const float* src,float* dst,const int* index,int width,int n,cudaStream_t s) {
    indexed_rows<<<dim3((width+1023)/1024,n),256,0,s>>>(
        reinterpret_cast<const float4*>(src),reinterpret_cast<float4*>(dst),index,width/4);
}

#ifdef AE_CUBLAS
namespace {
void blas(cublasStatus_t rc) {
    if (rc!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS projection failed: "+std::to_string(int(rc)));
}

constexpr int panel=1024;
constexpr int token_pitch(int n) { return (n+127)/128*128; }

cublasLtMatmulPreferenceOpaque_t preference(size_t capacity) {
    cublasLtMatmulPreferenceOpaque_t pref;
    blas(cublasLtMatmulPreferenceInit(&pref));
    blas(cublasLtMatmulPreferenceSetAttribute(&pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &capacity,sizeof(capacity)));
    return pref;
}

int setting(const cublasLtMatmulAlgo_t& algo,cublasLtMatmulAlgoConfigAttributes_t key) {
    int value;
    size_t size;
    blas(cublasLtMatmulAlgoConfigGetAttribute(&algo,key,&value,sizeof(value),&size));
    return value;
}

// For A[outputs, input] * X[input, tokens] the physical weight order is
// independent of the FP32 dot product. Respect the reference split along
// K: changing that split can eventually change a discrete router decision.
struct Recipe {
    cublasLtMatmulDescOpaque_t op{};
    cublasLtMatrixLayoutOpaque_t a{}, b{}, c{}, tail_a{}, tail_b{};
    cublasLtMatmulAlgo_t algo{};
    int step=0, span=0;
    bool unsplit=false, transpose_input=false;

    // Join FP16 panels only when the GPU has an unsplit FP32 accumulation
    // plan. Keep Ada's measured tile. Elsewhere ask the local planner for
    // both widths and require the same implementation and tile.
    Recipe(cublasLtHandle_t h,int m,int k,int n,size_t capacity,int sm) {
        blas(cublasLtMatmulDescInit(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        const auto left=CUBLAS_OP_T;
        blas(cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_TRANSA,&left,sizeof(left)));
        blas(cublasLtMatrixLayoutInit(&a,CUDA_R_16F,k,m,k));
        auto layout=[&](int width) {
            blas(cublasLtMatrixLayoutInit(&b,CUDA_R_16F,k,width,k));
            blas(cublasLtMatrixLayoutInit(&c,CUDA_R_32F,m,width,m));
        };
        if (sm==89) {
            layout(n);
            if (single_tile(h,capacity,CUBLASLT_MATMUL_TILE_128x128)) step=n;
            return;
        }
        auto pref=preference(capacity);
        auto native=[&](int width) {
            layout(width);
            cublasLtMatmulHeuristicResult_t r{};
            int count=0;
            if (cublasLtMatmulAlgoGetHeuristic(h,&op,&a,&b,&c,&c,&pref,1,&r,&count)!=CUBLAS_STATUS_SUCCESS ||
                !count || r.state!=CUBLAS_STATUS_SUCCESS) return false;
            algo=r.algo;
            return setting(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)<=1 && fits(h,capacity,&a,&b);
        };
        if (!native(TensorTile::max_tokens)) return;
        const auto narrow=algo;
        if (!native(n)) return;
        for (auto key:{CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID})
            if (setting(narrow,key)!=setting(algo,key)) return;
        step=n;
    }

    Recipe(cublasLtHandle_t h,int m,int k,int n,int pitch,size_t capacity,bool column) {
        auto pref=preference(capacity);
        auto choose=[&](bool transpose,int width) {
            blas(cublasLtMatmulDescInit(&op,CUBLAS_COMPUTE_32F_PEDANTIC,CUDA_R_32F));
            const auto left=transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
            blas(cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_TRANSA,&left,sizeof(left)));
            blas(cublasLtMatrixLayoutInit(&a,CUDA_R_32F,transpose?k:m,transpose?m:k,transpose?k:m));
            blas(cublasLtMatrixLayoutInit(&b,CUDA_R_32F,k,width,k));
            blas(cublasLtMatrixLayoutInit(&c,CUDA_R_32F,m,width,pitch));
            cublasLtMatmulHeuristicResult_t r{};
            int count=0;
            auto rc=cublasLtMatmulAlgoGetHeuristic(h,&op,&a,&b,&c,&c,&pref,1,&r,&count);
            if (rc!=CUBLAS_STATUS_SUCCESS || !count || r.state!=CUBLAS_STATUS_SUCCESS) return false;
            algo=r.algo;
            return true;
        };

        const int reference_width=std::min(panel,n);
        if (!choose(true,reference_width)) return;
        if (!column) {
            step=reference_width;
            return;
        }
        const auto reference=algo;
        const int split=setting(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
        const int width=split>1 ? reference_width : n;
        if (!choose(false,width)) return;
        if (split>1) {
            // Keep split boundaries and the final reduction implementation.
            algo=reference;
        } else {
            // With a single K interval, all full token panels may run together.
            unsplit=true;
            const int reduction=CUBLASLT_REDUCTION_SCHEME_NONE;
            blas(cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split)));
            blas(cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                       &reduction,sizeof(reduction)));
        }
        step=width;
    }

    bool fits(cublasLtHandle_t h,size_t capacity,cublasLtMatrixLayout_t left,cublasLtMatrixLayout_t right) {
        cublasLtMatmulHeuristicResult_t r{};
        auto rc=cublasLtMatmulAlgoCheck(h,&op,left,right,&c,&c,&algo,&r);
        return rc==CUBLAS_STATUS_SUCCESS && r.state==CUBLAS_STATUS_SUCCESS && r.workspaceSize<=capacity;
    }

    void validate(cublasLtHandle_t h,size_t capacity) {
        if (step && !fits(h,capacity,&a,&b)) step=0;
    }

    // An algorithm handle is device-specific. Recreate a split reduction
    // on the executing GPU from the peer's public configuration. For a
    // single K interval, the local pedantic kernel can keep its own tile.
    bool follow(cublasLtHandle_t h,const Recipe& peer) {
        if (!step || !peer.step) return false;
        auto read=[&](auto key) { return setting(peer.algo,key); };
        auto write=[&](auto key,int value) {
            return cublasLtMatmulAlgoConfigSetAttribute(&algo,key,&value,sizeof(value))==CUBLAS_STATUS_SUCCESS;
        };
        if (read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)<=1)
            return write(CUBLASLT_ALGO_CONFIG_SPLITK_NUM,1) &&
                   write(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_REDUCTION_SCHEME_NONE);
        constexpr auto f=CUDA_R_32F;
        if (cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F_PEDANTIC,f,f,f,f,f,read(CUBLASLT_ALGO_CONFIG_ID),
                                  &algo)!=CUBLAS_STATUS_SUCCESS) return false;
        for (auto key:{CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,
                       CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                       CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME})
            if (!write(key,read(key))) return false;
        return true;
    }

    // This reference kernel reduces eight 456-column dots and a final 448
    // in order. Run one unsplit GEMM per interval, adding the previous
    // output with beta=1. The 32 MiB result and each input slice fit in L2.
    bool sequence(cublasLtHandle_t h,size_t capacity,int m,int k) {
        constexpr int parts=9;
        if (setting(algo,CUBLASLT_ALGO_CONFIG_ID)!=0 ||
            setting(algo,CUBLASLT_ALGO_CONFIG_TILE_ID)!=CUBLASLT_MATMUL_TILE_128x64 ||
            setting(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)!=parts ||
            setting(algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)!=CUBLASLT_REDUCTION_SCHEME_INPLACE) return false;
        span=(k+parts-1)/parts;
        const int tail=k-(parts-1)*span;
        blas(cublasLtMatrixLayoutInit(&a,CUDA_R_32F,m,span,m));
        blas(cublasLtMatrixLayoutInit(&b,CUDA_R_32F,span,step,k));
        blas(cublasLtMatrixLayoutInit(&tail_a,CUDA_R_32F,m,tail,m));
        blas(cublasLtMatrixLayoutInit(&tail_b,CUDA_R_32F,tail,step,k));
        return single_tile(h,capacity,CUBLASLT_MATMUL_TILE_256x128,true);
    }

    bool single_tile(cublasLtHandle_t h,size_t capacity,int tile,bool tail=false) {
        auto pref=preference(capacity);
        cublasLtMatmulHeuristicResult_t choices[4]{};
        int count=0;
        if (cublasLtMatmulAlgoGetHeuristic(h,&op,&a,&b,&c,&c,&pref,4,choices,&count)!=CUBLAS_STATUS_SUCCESS)
            return false;
        for (int i=0;i<count;++i) {
            if (choices[i].state!=CUBLAS_STATUS_SUCCESS ||
                setting(choices[i].algo,CUBLASLT_ALGO_CONFIG_TILE_ID)!=tile) continue;
            algo=choices[i].algo;
            const int single=1,none=CUBLASLT_REDUCTION_SCHEME_NONE;
            if (cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&single,sizeof(single)) ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&none,sizeof(none)))
                continue;
            if (fits(h,capacity,&a,&b) && (!tail || fits(h,capacity,&tail_a,&tail_b))) return true;
        }
        return false;
    }

    template<bool Pair>
    bool slices(cublasLtHandle_t h,size_t capacity) {
        using P=detail::ProjectionSlices<Pair>;
        const int source=Pair ? CUBLASLT_MATMUL_TILE_64x64 : CUBLASLT_MATMUL_TILE_128x64;
        if (!step || setting(algo,CUBLASLT_ALGO_CONFIG_ID)!=0 ||
            setting(algo,CUBLASLT_ALGO_CONFIG_TILE_ID)!=source ||
            setting(algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)!=P::count ||
            setting(algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)!=CUBLASLT_REDUCTION_SCHEME_INPLACE) return false;
        auto layout=[](cublasLtMatrixLayout_t v,int m,int n,int pitch,int64_t stride) {
            const int count=P::batches;
            blas(cublasLtMatrixLayoutInit(v,CUDA_R_32F,m,n,pitch));
            blas(cublasLtMatrixLayoutSetAttribute(v,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count)));
            blas(cublasLtMatrixLayoutSetAttribute(v,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride)));
        };
        const auto no=CUBLAS_OP_N;
        blas(cublasLtMatmulDescSetAttribute(&op,CUBLASLT_MATMUL_DESC_TRANSA,&no,sizeof(no)));
        layout(&a,P::m,P::width,P::m,P::m*P::width);
        layout(&b,P::width,P::n,P::k,P::stride);
        layout(&c,P::m,P::n,P::m,P::m*P::n);
        return single_tile(h,capacity,Pair ? CUBLASLT_MATMUL_TILE_256x128 : CUBLASLT_MATMUL_TILE_128x128);
    }
};

// The packed layout interleaves four blocks at the same lane. A warp
// reads each quartet once and writes four coalesced FP32 rows.
template<bool Pair=false,class T>
__global__ void expand_quartets(const detail::Q8x4* weights,T* out) {
    const int first=blockIdx.x*blockDim.x+threadIdx.x;
    const int group=first/32%16, lane=first%32;
    const auto& tile=weights[first/512];
    const char4 code=tile.code[group][lane];
    const auto* scale=tile.scale+group*4;
    T* row=out+first/32*128+lane;
    auto write=[&](int j,float value) {
        if constexpr (Pair) {
            const auto hi=__float2half_rn(value);
            row[j]=hi;
            row[j+gridDim.x*1024]=__float2half_rn((value-__half2float(hi))*detail::residual_gain);
        } else row[j]=value;
    };
    write(0,code.x*__half2float(scale[0]));
    write(32,code.y*__half2float(scale[1]));
    write(64,code.z*__half2float(scale[2]));
    write(96,code.w*__half2float(scale[3]));
}

void pack_tensor(Encoding enc,const void* packed,__half* out,int count,bool pair,cudaStream_t s) {
    if (enc==Encoding::Q8x4) {
        const auto* q=static_cast<const detail::Q8x4*>(packed);
        if (pair) expand_quartets<true><<<count/1024,256,0,s>>>(q,out);
        else expand_quartets<<<count/1024,256,0,s>>>(q,out);
    } else detail::split_half(enc,packed,out,count,pair,s);
}

bool qualify_q8(std::byte* tile,cudaStream_t stream,cublasHandle_t h,MatrixPolicy p) {
    using namespace detail::q8_product;
    using namespace probe;
    if (!p.paired_q8()) {
        cudaFuncAttributes a{};
        check(cudaFuncGetAttributes(&a,mul_wide));
        if (a.ptxVersion<80 || a.maxThreadsPerBlock<256) return false;
    }
    return qualify(tile,stream,[&](const detail::Q8x4* w,const float* x,float* y,float* scratch) {
        if (p.paired_q8()) {
            auto* a=reinterpret_cast<__half*>(scratch);
            auto* b=a+2*n*k;
            detail::split_half(Encoding::F32,x,a,n*k,true,stream);
            pack_tensor(Encoding::Q8x4,w,b,m*k,true,stream);
            return detail::tensor_dot(h,b,a,y,m,n,k,pitch,true)==CUBLAS_STATUS_SUCCESS;
        }
        execute(w,nullptr,x,y,scratch,k,m,n,pitch,stream,q8_resolve(p.q8,n));
        return true;
    });
}

// One CTA stages 32 weight rows. Transpose codes in shared memory;
// combine each with its own FP16 scale only when writing the GEMM panel.
__global__ void expand_columns(const detail::Q8x4* weights,float* out,int cols,int rows) {
    __shared__ char4 codes[32][33];
    __shared__ uint2 scales[32];
    const int lane=threadIdx.x, warp=threadIdx.y;
    const int group=blockIdx.y%16;
    const int row=blockIdx.x*32;
    const auto* tile=weights+row*(cols/2048)+blockIdx.y/16;
    #pragma unroll
    for (int r=warp;r<32;r+=8) {
        const auto& block=tile[r*(cols/2048)];
        codes[r][lane]=block.code[group][lane];
        if (!lane) scales[r]=reinterpret_cast<const uint2*>(block.scale)[group];
    }
    __syncthreads();
    const auto s=scales[lane];
    #pragma unroll
    for (int j=warp;j<32;j+=8) {
        const char4 code=codes[lane][j];
        float* dest=out+(blockIdx.y*128+j)*rows+row+lane;
        dest[0]=code.x*__half2float(__ushort_as_half(s.x));
        dest[32*rows]=code.y*__half2float(__ushort_as_half(s.x>>16));
        dest[64*rows]=code.z*__half2float(__ushort_as_half(s.y));
        dest[96*rows]=code.w*__half2float(__ushort_as_half(s.y>>16));
    }
}

template<class T,bool Pad=false>
__global__ void columns(const T* packed,float* out,int cols,int rows,int valid=0) {
    __shared__ float values[32][33];
    const int j=threadIdx.x, r=threadIdx.y;
    const int col=blockIdx.y*32, row=blockIdx.x*32;
    #pragma unroll
    for (int i=r;i<32;i+=8)
        values[i][j]=Pad && row+i>=valid ? 0.f : detail::value(packed,(row+i)*cols+col+j);
    __syncthreads();
    #pragma unroll
    for (int i=r;i<32;i+=8) out[(col+i)*rows+row+j]=values[j][i];
}

void transpose(const float* x,float* out,int cols,int n,cudaStream_t s) {
    const int pitch=token_pitch(n);
    const dim3 grid(pitch/32,cols/32),block(32,8);
    if (pitch==n) columns<<<grid,block,0,s>>>(x,out,cols,n);
    else columns<float,true><<<grid,block,0,s>>>(x,out,cols,pitch,n);
}

void unpack(Encoding enc,const void* src,float* out,int cols,int rows,bool column,cudaStream_t s) {
    const int count=cols*rows;
    if (enc==Encoding::Q8x4) {
        auto* p=static_cast<const detail::Q8x4*>(src);
        if (column) expand_columns<<<dim3(rows/32,cols/128),dim3(32,8),0,s>>>(p,out,cols,rows);
        else expand_quartets<<<count/1024,256,0,s>>>(p,out);
    } else detail::dispatch(enc,[=](auto tag) {
        auto* p=static_cast<decltype(tag)>(src);
        if (column) columns<<<dim3(rows/32,cols/32),dim3(32,8),0,s>>>(p,out,cols,rows);
        else detail::expand<false>(p,out,count,s);
    });
}
}

struct Dense::Backend {
    MatrixPolicy policy{};
    ExpertPolicy routed;
    bool q8_ready=false,block_q8=false,trace_input=false;
    cublasHandle_t blas_handle=nullptr;
    cublasLtHandle_t lt=nullptr;
    cublasLtHandle_t planner=nullptr;
    int device=-1, reference=-1, l2=0;
    int join_from=0;
    std::map<int,Recipe> wide;
    bool follow_ada=false;
    std::map<std::array<int,7>,Recipe> plans;
    std::optional<Recipe> gate, mixer;

    template<bool Pair>
    bool sliced(const void* a,const void* b,const float* x,float* y,float* slab,cudaStream_t s,
                float* packed=nullptr) {
        using P=detail::ProjectionSlices<Pair>;
        constexpr int rows=Pair ? P::m/2 : P::m;
        constexpr int weights=P::count*P::m*P::width;
        static_assert(weights+P::batches*P::m*P::n<=max_elements);
        auto& plan=Pair?gate:mixer;
        if (!plan) {
            plan.emplace(lt,rows,P::k,P::n,rows,work,Pair);
            if (!plan->slices<Pair>(lt,work)) plan->step=0;
        }
        if (!plan->step) return false;
        if (a) {
            const dim3 grid(P::width/32,(P::m+31)/32,P::count);
            detail::sliced_weights<Pair><<<grid,dim3(32,8),0,s>>>(static_cast<const detail::Q8*>(a),
                                                                 static_cast<const detail::Q8*>(b),slab);
        }
        const float one=1,zero=0;
        auto* parts=slab+weights;
        for (int i=0;i<P::count;i+=P::batches) {
            blas(cublasLtMatmul(lt,&plan->op,&one,slab+i*P::width*P::m,&plan->a,x+i*P::stride,&plan->b,
                                 i?&one:&zero,parts,&plan->c,parts,&plan->c,&plan->algo,slab+max_elements,work,s));
        }
        if constexpr (!Pair) {
            static_assert(P::batches==5);
            if (packed) {
                activate_hc(y,s,P::n,packed,rows,parts);
                return true;
            }
        }
        detail::reduce_slices<Pair><<<rows*P::n/256,256,0,s>>>(parts,y);
        return true;
    }

    // These FP32 projections are split along K on a 128-SM Ada. Joining
    // whole token panels gives the same kernel more independent columns.
    bool join(int m,int k,int n,int pitch) const {
        if (n<=panel || n>4096 || n%panel) return false;
        if (follow_ada) return pitch==m;
        if (!join_from || n<join_from) return false;
        // A model-specific unpacker may expose only a stripe of the rows.
        // Join its full token panels using the original FP32 kernel and pitch.
        if (m>=1024 && k>=1024 && m%128==0 && k%128==0 && pitch>=m) return true;
        if (pitch!=m) return false;
        return (k==2048 && (m==64 || m==128 || m==256 || m==512)) || (k==4096 && m==2048);
    }

    // Different SM counts can change the reduction tree even on sibling GPUs.
    // Choose on the first stage, then validate against this device and slab.
    // Planning owns a private handle. A hit never changes the current device.
    struct Select {
        int restore;
        Select(int to,int from) : restore(from) { check(cudaSetDevice(to)); }
        ~Select() { cudaSetDevice(restore); }
    };

    Recipe& recipe(int m,int k,int n,int pitch,bool column,int height=0,bool transpose_input=false) {
        const auto key=std::array{m,k,n,pitch,int(column),height,int(transpose_input)};
        if (auto it=plans.find(key); it!=plans.end()) return it->second;
        if (plans.size()>=256) plans.clear();
        auto build=[&] {
            if (!planner) return Recipe(lt,m,k,n,pitch,work,column);
            Select select(reference,device);
            return Recipe(planner,m,k,n,pitch,work,column);
        };
        auto plan=build();
        if (follow_ada) {
            auto local=Recipe(lt,m,k,n,pitch,work,column);
            if (!local.follow(lt,plan)) local.step=0;
            plan=local;
        }
        plan.validate(lt,work);
        if (join_from && column && plan.unsplit && plan.step==n && m==2048 && k==512 &&
            (n==2*panel || n==4*panel) && pitch==m) {
            auto wide=plan;
            if (wide.single_tile(lt,work,CUBLASLT_MATMUL_TILE_256x128)) plan=wide;
        }
        if (transpose_input && plan.unsplit && plan.step==n) {
            auto alt=plan;
            const auto trans=CUBLAS_OP_T;
            blas(cublasLtMatmulDescSetAttribute(&alt.op,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof(trans)));
            blas(cublasLtMatrixLayoutInit(&alt.b,CUDA_R_32F,n,k,token_pitch(n)));
            alt.transpose_input=true;
            if (alt.fits(lt,work,&alt.a,&alt.b)) plan=alt;
        }
        if (!height && plan.step==panel && join(m,k,n,pitch)) {
            // A short tail always keeps its own original plan.
            auto wide=plan;
            blas(cublasLtMatrixLayoutInit(&wide.b,CUDA_R_32F,k,n,k));
            blas(cublasLtMatrixLayoutInit(&wide.c,CUDA_R_32F,m,n,pitch));
            wide.step=n;
            wide.validate(lt,work);
            const bool sequence=column && k==4096 && m==2048 && n==4096;
            if (wide.step && (!sequence || wide.sequence(lt,work,m,k))) plan=wide;
            else if (!column && reference<0) plan.step=0;
        }
        if (height && plan.step) {
            // Keep the full matrix's K splits and reduction, even on a smaller slab.
            blas(cublasLtMatrixLayoutInit(&plan.a,CUDA_R_32F,height,k,height));
            blas(cublasLtMatrixLayoutInit(&plan.c,CUDA_R_32F,height,n,pitch));
            plan.validate(lt,work);
        }
        if (follow_ada && !plan.step)
            throw std::runtime_error("strict Ada/Volta reduction unavailable, retry without --prefill-helper");
        return plans.emplace(key,plan).first->second;
    }

    ~Backend() {
        if (planner) {
            cudaSetDevice(reference);
            cublasLtDestroy(planner);
            cudaSetDevice(device);
        }
        if (lt) cublasLtDestroy(lt);
        if (blas_handle) cublasDestroy(blas_handle);
    }

};

void Dense::init(MatrixProfile profile) {
    const int reference=reference_;
    backend_=std::make_unique<Backend>();
    auto& h=backend_->blas_handle;
    blas(cublasCreate(&h));
    blas(cublasSetStream(h,stream_));
    blas(cublasSetWorkspace(h,storage_.data()+tile,work));
    blas(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    auto arch=[](int id) {
        int major,minor;
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,id));
        check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,id));
        return 10*major+minor;
    };
    auto& b=*backend_;
    check(cudaGetDevice(&b.device));
    bunny::load();
    const int sm=arch(b.device);
    b.policy=MatrixPolicy::resolve(profile,sm);
    half_mix_=sm>=80 && profile.dense==MatmulMode::fast && half_mix_supported();
    const bool needs_mma=profile.routed!=RoutedMath::fp32 || profile.compressed_q8;
    b.routed={sm,sm>=80 && needs_mma && routed_tensor_supported()};
    // Until broader device and quality validation, SM75 integer IQ is opt-in.
    // Check both the compiled target and the physical model; a GTX 16-series
    // device reports 7.5 too, despite lacking tensor cores.
    if (sm==75 && needs_mma) {
        const char* option=std::getenv("AE_TURING_MMA");
        if (option && std::string_view(option)=="1") {
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop,b.device));
            b.routed.turing_mma=turing_tensor_device(prop.name) && routed_tensor_target()==75;
        }
    }
    if (sm==70 && needs_mma && routed_tensor_target()==70) {
        b.routed.volta_min_rows=volta_mma_rows(1024);
        b.routed.volta_panel_rows=volta_mma_rows(512);
    }
    if (b.policy.q8_candidate() || b.policy.paired_q8()) {
        static_assert(detail::q8_product::probe::bytes<=tile);
        b.q8_ready=(b.policy.paired_q8() || b.routed.integer_mma) &&
            qualify_q8(storage_.data(),stream_,h,b.policy);
        b.trace_input=std::getenv("AE_BUNNY_TRACE")!=nullptr;
        if (b.trace_input)
            std::fprintf(stderr,"ae.bunny device=%d sm=%d op=q8x4 math=%s status=%s\n",b.device,sm,
                         b.policy.paired_q8() ? "fp16-pair" : "i8x3",
                         b.q8_ready ? "verified" : "fallback-fp32");
    }
    const int source_sm=reference>=0 ? arch(reference) : -1;
    b.follow_ada=sm==70 && source_sm==89 && profile.dense==MatmulMode::strict && profile.routed==RoutedMath::fp32;
    if (sm<80 && !b.follow_ada) {
        if (sm>=70 && profile.dense==MatmulMode::fast) blas(cublasLtCreate(&b.lt));
        return;
    }
    check(cudaDeviceGetAttribute(&b.l2,cudaDevAttrL2CacheSize,b.device));
    blas(cublasLtCreate(&b.lt));
    if (sm==89 && reference<0 && profile.dense==MatmulMode::strict) {
        const char* option=std::getenv("AE_DENSE_JOIN");
        // 0 restores the original plans. 1 also joins two or three panels.
        if (!option || std::string_view(option)=="1") {
            int count;
            check(cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,b.device));
            if (count==128 && b.l2>=(64<<20)) b.join_from=option ? 2*panel : 4*panel;
        }
    }
    // The guarded prefix uses the same HC Up geometry for IQ and Q6.
    // Resolve the first Lt plan while binding weights, before any request.
    if (b.join_from && profile.compressed_q8) b.recipe(8192,256,panel,8192,true);
    if (source_sm!=sm && !b.follow_ada) return;
    b.reference=reference;
    if (reference!=b.device) {
        Backend::Select select(reference,b.device);
        blas(cublasLtCreate(&b.planner));
    }
}

ExpertPath Dense::experts(Encoding bank,int n,RoutedMath request) const {
    if (!backend_) return {};
    return {storage_.data(),backend_->routed.select(request,bank,n),backend_->l2};
}

void Dense::enable_volta_tail() {
    if (backend_) backend_->routed.compensated_tail=true;
}

void Dense::enable_resident_tiles(Dense& prefix) {
    if (!backend_ || !prefix.backend_) return;
    auto& early=*prefix.backend_;
    // join_from identifies the validated local SM89 reduction plan.
    // Respect an explicitly pinned Q8 kernel and the device's MMA coverage.
    if (!early.join_from || !early.policy.tune_q8 ||
        !early.q8_ready || !backend_->routed.integer_mma) return;
    const auto& up=early.recipe(8192,256,panel,8192,true);
    if (!up.step || !up.unsplit) return;
    early.block_q8=backend_->block_q8=true;
    backend_->routed.compensated_tail=true;
}

MatrixPath Dense::path(Encoding enc,int k,int m,int n,bool retained) const {
    if (!backend_) return {Layout::original,false};
    const auto& policy=backend_->policy;
    auto view=policy.select(enc,k,m,n,retained);
    if (view.layout==Layout::pair && policy.paired_q8() && !backend_->q8_ready)
        return {Layout::rows,false};
    if (backend_->block_q8 && !window_panel_)
        view=block_tail(view,enc,k,m,n,retained && policy.prepare(enc,k,m)==Layout::q8_digits);
    if (view.layout==Layout::q8_digits &&
        ((!backend_->q8_ready && !backend_->block_q8) || q8_scratch(k,m,n,view.retained,view.q8)>tile))
        return {Layout::columns,false};
    return view;
}

bool Dense::independent_panels(int rows) const {
    return backend_ && backend_->join_from && rows==panel;
}

const float* Dense::unsplit_columns(Encoding enc,const void* src,int cols,int rows,int n,
                                    const void* retained,const float* short_fp32) const {
    if (n>panel || size_t(cols)*rows>max_elements) return nullptr;
    const auto view=path(enc,cols,rows,n,retained!=nullptr);
    if (view.layout!=Layout::columns) return nullptr;
    const auto& plan=backend_->recipe(rows,cols,n,rows,true);
    if (!plan.step || !plan.unsplit) return nullptr;
    // A short tile can request FP32 columns while the retained view is FP16.
    if (view.retained) return static_cast<const float*>(retained);
    if (short_fp32) return short_fp32;
    auto* out=storage_.data<float>();
    unpack(enc,src,out,cols,rows,true,stream_);
    return out;
}

void Dense::retain(Encoding enc,const void* src,void* out,int cols,int rows,cudaStream_t s,bool short_fp32) const {
    const auto policy=short_fp32 ? MatrixPolicy{MatmulMode::strict,backend_->policy.sm} : backend_->policy;
    const auto grid=codec::PanelGrid::fit(cols,rows,max_elements,rows);
    const int capacity=grid.height;
    if (!capacity) throw std::invalid_argument("weight row exceeds projection slab");
    const auto stride=rows>capacity ? row_bytes(enc,cols) : 0;
    auto* dest=reinterpret_cast<std::byte*>(out);
    for (int start=0;start<rows;start+=capacity) {
        const int m=grid.count(start);
        const auto* packed=static_cast<const std::byte*>(src)+start*stride;
        const auto layout=policy.prepare(enc,cols,m);
        if (layout==Layout::q8_digits && enc==Encoding::Q5_K)
            detail::q8_product::prepare_affine5(packed,dest,m,s);
        else if (layout==Layout::q8_digits)
            detail::q8_product::prepare(packed,dest,cols,m,s);
        else if (layout==Layout::half || layout==Layout::pair)
            pack_tensor(enc,packed,reinterpret_cast<__half*>(dest),cols*m,layout==Layout::pair,s);
        else unpack(enc,packed,reinterpret_cast<float*>(dest),cols,m,layout==Layout::columns,s);
        dest+=policy.retained_bytes(enc,cols,m);
    }
}

bool Dense::gate_up_q8(const void* gate,const void* up,const float* x,float* y,int cols,int rows,int n) const {
    using P=detail::ProjectionSlices<true>;
    return backend_ && backend_->join_from && cols==P::k && rows==P::m/2 && n==P::n &&
           backend_->sliced<true>(gate,up,x,y,storage_.data<float>(),stream_);
}

bool Dense::mix_down_q8(const void* down,const float* x,float* low,float* packed) const {
    if (block_mixer()) {
        using S=detail::q8_product::block32::Mixer;
        static_assert(S::bytes<=tile && S::n==panel);
        detail::q8_product::block32::mixer(down,x,low,storage_.data(),stream_,packed);
        return true;
    }
    return backend_ && backend_->join_from &&
           backend_->sliced<false>(down,nullptr,x,low,storage_.data<float>(),stream_,packed);
}

bool Dense::block_mixer() const {
    return backend_ && backend_->block_q8 && backend_->policy.compressed_q8;
}

bool Dense::short_panel(Encoding enc,const void* weights,const float* x,float* y,int cols,int rows,int n,
                        cudaStream_t stream) const {
    if (!backend_ || backend_->policy.sm!=89 || backend_->l2<(64<<20) ||
        cols!=2048 || rows%32 ||
        (reinterpret_cast<std::uintptr_t>(weights) | reinterpret_cast<std::uintptr_t>(x))%16) return false;
    if (enc==Encoding::Q8x4 && rows>=8192)
        return detail::short_q8::launch<detail::Q8x4>(weights,x,y,rows,n,stream);
    // The 4/6/8-row vocabulary path was measured on large-L2 Ada only.
    if (enc==Encoding::Q8_0 && rows>=65536 && (n>=12 || backend_->l2>(64<<20)))
        return detail::short_q8::launch<detail::Q8>(weights,x,y,rows,n,stream);
    return false;
}

const void* Dense::borrow_half(Encoding enc,const void* packed,int count,int offset) const {
    if (enc==Encoding::F16) return packed;
    if (size_t(offset)+count>tile/sizeof(__half)) return nullptr;
    auto* out=storage_.data<__half>()+offset;
    pack_tensor(enc,packed,out,count,false,stream_);
    return out;
}

void Dense::multiply_half(const void* weights,const void* input,float* output,int cols,int rows,int n) const {
    blas(detail::tensor_dot(backend_->blas_handle,static_cast<const __half*>(weights),
        static_cast<const __half*>(input),output,rows,n,cols,rows,false));
}

void Dense::retain_q8_digits(const void* q8x4,void* dest,int k,int m) const {
    detail::q8_product::prepare(q8x4,dest,k,m,stream_);
}

bool Dense::multiply_fixed(Encoding enc,const void* w,const float* x,float* y,
                           int k,int m,int n,int pitch,void* wide,const void* q8_digits) const {
    if (!backend_ || backend_->policy.sm<80 || n<fixed_min_rows || n>(wide ? 8192 : 4096)) return false;
    if (!pitch) pitch=m;
    if (enc==Encoding::Q6_K && k==detail::q6_binary::cols && m%64==0 &&
        detail::q6_binary::bytes(m,wide ? 0 : n)<=tile) {
        detail::q6_binary::execute(w,x,y,m,n,pitch,storage_.data(),wide,stream_);
        return true;
    }
    if (enc==Encoding::Q8x4 && k==6144 && m==2560) {
        static_assert(q8_scratch(6144,2560,4096,false,Q8Kernel::block32)<=tile);
        if (wide && !q8_digits) {
            retain_q8_digits(w,storage_.data(),k,m);
            q8_digits=storage_.data();
        }
        detail::q8_product::execute(w,q8_digits,x,y,wide ? wide : storage_.data(),k,m,n,pitch,stream_,Q8Kernel::block32);
        return true;
    }
    return false;
}

Dense::Block32 Dense::block32(int m,int n,bool affine,void* wide) const {
    if (!backend_ || backend_->policy.sm<80 || n<fixed_min_rows || n>(wide ? 8192 : 4096) || m%128) return {};
    constexpr int k=2560;
    const auto bytes=wide ? 0 : q8_padded(n)*(3*k+k/32*2*sizeof(float));
    const auto count=size_t(k)*m;
    if (bytes+count+count/32*(affine ? 2 : 1)*sizeof(float)>tile) return {};
    auto* w=reinterpret_cast<int4*>(storage_.data()+bytes);
    auto* sw=reinterpret_cast<float2*>(w+count/16);
    return {w,sw,affine ? sw+count/64 : nullptr,wide ? wide : storage_.data()};
}

namespace {
template<int K>
__global__ __launch_bounds__(256,2)
void affine32(const detail::q8_product::Weight* w,const detail::q8_product::Activation* x,
              const float2* sw,const float* sx,float* y,int pitch,int n,const float2* offsets) {
    const auto* sums=reinterpret_cast<const float2*>(sx+gridDim.y*64*(K/32));
    detail::q8_product::product<2,4,Q8Kernel::block32,1,true>(w,x,sw,sx,y,pitch,K/32,n,offsets,sums);
}

template<int K>
void project_groups(const void* codes,const float2* scales,const float2* offsets,void* input,
                    const float* x,float* y,int m,int n,int pitch,cudaStream_t stream) {
    using namespace detail::q8_product;
    const int padded=q8_padded(n);
    auto* a=static_cast<Activation*>(input);
    auto* sx=reinterpret_cast<float*>(a+padded*(K/256));
    const auto* w=static_cast<const Weight*>(codes);
    const dim3 threads(32,8),grid(m/128,padded/64);
    if (x) detail::q8_product::block32::split<K,false,true><<<dim3(K/256,padded/8),threads,0,stream>>>(
        reinterpret_cast<const float4*>(x),a,sx,n);
    if (offsets)
        affine32<K><<<grid,threads,0,stream>>>(w,a,scales,sx,y,pitch,n,offsets);
    else
        mul_block32<K><<<grid,threads,0,stream>>>(w,a,scales,sx,y,pitch,n);
}
}

void Dense::product32(Block32 panel,const float* x,float* y,int m,int n,int pitch) const {
    project_groups<2560>(panel.codes,panel.scales,panel.offsets,panel.input,x,y,m,n,pitch,stream_);
}

bool Dense::multiply(Encoding enc,const void* src,const float* x,float* y,int cols,int rows,int n,
                     int pitch,const void* retained,const float* short_fp32) const {
    if (!backend_ || rows<64 || n<32) return false;
    auto grid=codec::PanelGrid::fit(cols,rows,max_elements,rows);
    auto& capacity=grid.height;
    if (!capacity) return false;
    if (!pitch) pitch=rows;
    auto& lib=*backend_;
    // Only the whole projection identifies the cached layout. A tail
    // falling back to FP32 must not rediscover it as narrower FP32 stripes.
    auto view=path(enc,cols,rows,n,retained!=nullptr);
    if (!view.retained) retained=nullptr;
    if (view.layout==Layout::q8_digits && view.q8!=Q8Kernel::block32 && lib.policy.tune_q8 && pitch==rows) {
        const int kernel=bunny::q8(rows,n,view.retained,tile,stream_);
        if (kernel>=0) view.q8=q8_resolve(static_cast<Q8Kernel>(kernel),n);
    }
    if (lib.trace_input && cols==2048 && (view.layout==Layout::q8_digits || view.layout==Layout::pair)) {
        const char* op=enc==Encoding::Q5_K ? "q5k-input" : enc==Encoding::Q6_K ? "q6k-input" : "q8x4-input";
        std::fprintf(stderr,"ae.bunny device=%d sm=%d op=%s kernel=%s n=%d m=%d retained=%d\n",
                     lib.device,lib.policy.sm,op,view.layout==Layout::pair ? "fp16-pair" : q8_name(view.q8),
                     n,rows,int(view.retained));
        lib.trace_input=false;
    }
#ifdef AE_LAYER_TIMING
    last_projection=view;
#endif
    if (view.layout==Layout::q8_digits) {
        if (enc==Encoding::Q5_K) {
            constexpr int k=2048;
            constexpr auto bytes=k*12288*5/4;
            static_assert(bytes+4096*(3*k+k/32*2*sizeof(float))<=tile);
            auto* data=storage_.data();
            if (!retained) detail::q8_product::prepare_affine5(src,data,rows,stream_);
            const void* w=retained ? retained : data;
            const auto* sw=reinterpret_cast<const float2*>(static_cast<const std::byte*>(w)+rows*k);
            project_groups<k>(w,sw,sw+rows*k/64,retained ? data : data+bytes,x,y,rows,n,pitch,stream_);
        } else detail::q8_product::execute(src,retained,x,y,storage_.data(),cols,rows,n,pitch,stream_,view.q8);
        return true;
    }
    using Mix=detail::ProjectionSlices<false>;
    if (lib.join_from && enc==Encoding::Q8_0 && rows==Mix::m && cols==Mix::k && n==Mix::n && pitch==rows &&
        lib.sliced<false>(src,nullptr,x,y,storage_.data<float>(),stream_)) return true;
    Recipe* stripe=nullptr;
    const bool large=lib.join_from && cols==2048 && (rows==8192 || rows==12288) && pitch==rows &&
                     (enc==Encoding::Q8x4 || enc==Encoding::BF16);
    // A temporary large projection reuses one transposed input across two
    // equal output stripes. The 32 MiB input and 48 MiB weight fit together.
    if (!retained && large && (n==2*panel || n==4*panel)) {
        auto& r=lib.recipe(rows,cols,n,pitch,true,rows/2,true);
        if (r.transpose_input && r.step==n) {
            stripe=&r;
            capacity=rows/2;
            auto* tmp=storage_.data<float>()+capacity*cols;
            transpose(x,tmp,cols,n,stream_);
            x=tmp;
        }
    }
    // Leave a third of L2 for packed rows, input and output. Reuse the same
    // FP32 slab so short, uncached Q8 projections need fewer DRAM transfers.
    if (!short_fp32 && enc==Encoding::Q8x4 && n<=std::min(256,panel) && capacity==rows && lib.l2) {
        const int target=lib.l2/(6*cols);
        int h=rows;
        while (h>target && h%256==0) h/=2;
        if (!view.retained && view.layout==Layout::columns && h<rows && h>=1024 && h<=target &&
            path(enc,cols,h,n).layout==Layout::columns) {
            auto& r=lib.recipe(rows,cols,n,pitch,true,h);
            if (r.step) { stripe=&r; capacity=h; }
        }
    }
    const float one=1,zero=0;
    auto* data=static_cast<const std::byte*>(retained);
    const auto stride=rows>capacity ? row_bytes(enc,cols) : 0;
    for (int start=0;start<rows;start+=capacity) {
        const int m=grid.count(start);
        const auto* packed=static_cast<const std::byte*>(src)+start*stride;
        const auto plan=path(enc,cols,m,n,retained!=nullptr);
        const auto* cache=plan.retained ? reinterpret_cast<const float*>(data) : nullptr;
        if (data) data+=lib.policy.retained_bytes(enc,cols,m);
        if (plan.tensor()) {
            // Pack X once per slice. W is either immutable or rebuilt in
            // panels in the remainder of the same bounded expansion slab.
            const bool pair=plan.layout==Layout::pair;
            const int planes=pair?2:1;
            auto* a=storage_.data<__half>();
            // The two large attention projections share K and N.
            const bool full=lib.lt && !pair && n==4*panel && pitch==m;
            if (full && cols==2048 && (m==8192 || m==12288)) {
                auto [pos,inserted]=lib.wide.try_emplace(m,lib.lt,m,cols,n,work,lib.policy.sm);
                auto& wide=pos->second;
                if (inserted && std::getenv("AE_BUNNY_TRACE"))
                    std::fprintf(stderr,"ae.bunny device=%d sm=%d op=fp16-panel channels=%d rows=%d\n",
                                 lib.device,lib.policy.sm,m,wide.step ? wide.step : TensorTile::max_tokens);
                if (wide.step) {
                    detail::split_half(Encoding::F32,x,a,n*cols,false,stream_);
                    const void* weights=cache ? cache : borrow_half(enc,packed,m*cols,n*cols);
                    blas(cublasLtMatmul(lib.lt,&wide.op,&one,weights,&wide.a,a,&wide.b,&zero,y,&wide.c,
                                        y,&wide.c,&wide.algo,storage_.data()+tile,work,stream_));
                    continue;
                }
            }
            // A Q8 pair can fill the whole window. When W and X together
            // exceed the slab, stripe W once instead of repacking it for
            // every input panel.
            const int limit=pair && lib.policy.paired_q8() ? 4*panel : TensorTile::max_tokens;
            const auto fit=TensorTile::fit(enc,plan.layout,cols,m,n,cache!=nullptr,tile,limit);
            const int width=full && lib.policy.sm==89 && cols==512 && m==2048 ? n : fit.tokens;
            auto* b=a+width*cols*planes;
            const auto* direct=cache ? reinterpret_cast<const __half*>(cache) :
                               fit.direct ? reinterpret_cast<const __half*>(packed) : nullptr;
            for (int j=0;j<n;j+=width) {
                const int count=std::min(width,n-j);
                detail::split_half(Encoding::F32,x+j*cols,a,count*cols,pair,stream_);
                for (int r=0;r<m;r+=fit.channels) {
                    const int size=std::min(fit.channels,m-r);
                    if (!direct && (!j || fit.channels<m))
                        pack_tensor(enc,packed+r*row_bytes(enc,cols),b,size*cols,pair,stream_);
                    blas(detail::tensor_dot(lib.blas_handle,direct ? direct : b,a,y+j*pitch+start+r,size,count,cols,pitch,pair));
                }
            }
            continue;
        }
        const bool column=plan.layout==Layout::columns;
        const float* expanded=cache ? cache : short_fp32;
        bool transposed=column;
        if (enc==Encoding::F32) expanded=reinterpret_cast<const float*>(packed);

        // Cover the full panels and the remainder with the same view. For
        // the final 1..31 tokens keep the native reduction and row layout.
        for (int j=0;j<n;) {
            const int count=n-j>=panel ? (n-j)/panel*panel : n-j;
            const bool prefer=column && count>=32;
            auto* recipe=stripe;
            if (!recipe && (prefer || lib.reference>=0 || lib.join(m,cols,count,pitch))) {
                const bool xt=large && cache && count>=896 && count<=4*panel;
                recipe=&lib.recipe(m,cols,count,pitch,prefer,0,xt);
            }
            if (recipe && !recipe->step) recipe=nullptr;
            const bool use_columns=prefer && recipe;
            if (!expanded || transposed!=use_columns) {
                unpack(enc,packed,storage_.data<float>(),cols,m,use_columns,stream_);
                expanded=storage_.data<float>();
                transposed=use_columns;
            }
            const int step=recipe ? recipe->step : std::min(count,panel);
            for (const int stop=j+count;j<stop;j+=step) {
                auto* dst=y+j*pitch+start;
                if (recipe) {
                    auto& r=*recipe;
                    const float* input=x+j*cols;
                    if (r.transpose_input && !stripe) {
                        auto* tmp=storage_.data<float>();
                        transpose(input,tmp,cols,step,stream_);
                        input=tmp;
                    }
                    const int span=r.span ? r.span : cols;
                    for (int k=0;k<cols;k+=span) {
                        const bool last=cols-k<span;
                        blas(cublasLtMatmul(lib.lt,&r.op,&one,expanded+k*m,last ? &r.tail_a : &r.a,
                                             input+k,last ? &r.tail_b : &r.b,k ? &one : &zero,dst,&r.c,
                                             dst,&r.c,&r.algo,storage_.data()+tile,work,stream_));
                    }
                } else {
                    blas(cublasSgemm(lib.blas_handle,CUBLAS_OP_T,CUBLAS_OP_N,m,step,cols,
                                      &one,expanded,cols,x+j*cols,cols,&zero,dst,pitch));
                }
            }
        }
    }
    return true;
}
#else
struct Dense::Backend {};
void Dense::init(MatrixProfile) {
    throw std::invalid_argument("SGEMM needs -DAE_CUBLAS=ON");
}
ExpertPath Dense::experts(Encoding,int,RoutedMath) const { return {}; }
void Dense::enable_resident_tiles(Dense&) {}
void Dense::enable_volta_tail() {}
bool Dense::block_mixer() const { return false; }
MatrixPath Dense::path(Encoding,int,int,int,bool) const { return {Layout::original,false}; }
bool Dense::independent_panels(int) const { return false; }
const float* Dense::unsplit_columns(Encoding,const void*,int,int,int,const void*,const float*) const { return nullptr; }
void Dense::retain(Encoding,const void*,void*,int,int,cudaStream_t,bool) const {
    throw std::invalid_argument("SGEMM needs -DAE_CUBLAS=ON");
}
bool Dense::gate_up_q8(const void*,const void*,const float*,float*,int,int,int) const { return false; }
bool Dense::mix_down_q8(const void*,const float*,float*,float*) const { return false; }
bool Dense::short_panel(Encoding,const void*,const float*,float*,int,int,int,cudaStream_t) const { return false; }
bool Dense::multiply(Encoding,const void*,const float*,float*,int,int,int,int,const void*,const float*) const { return false; }
void Dense::retain_q8_digits(const void*,void*,int,int) const {
    throw std::invalid_argument("Q8 projection needs -DAE_CUBLAS=ON");
}
bool Dense::multiply_fixed(Encoding,const void*,const float*,float*,int,int,int,int,void*,const void*) const { return false; }
Dense::Block32 Dense::block32(int,int,bool,void*) const { return {}; }
void Dense::product32(Block32,const float*,float*,int,int,int) const {}
const void* Dense::borrow_half(Encoding,const void*,int,int) const { return nullptr; }
void Dense::multiply_half(const void*,const void*,float*,int,int,int) const {
    throw std::invalid_argument("FP16 projection needs -DAE_CUBLAS=ON");
}
#endif
Dense::~Dense()=default;
}
