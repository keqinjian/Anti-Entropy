#include "codec/expert_pull.hpp"
#include "backends/memory.hpp"
#include <cuda/atomic>

namespace ae::codec {
namespace {
// Down tags occupy the front of the loan directory. Nonnegative reverse
// tags still refer to whole experts. -1 means absent, -2-slot means Down.
// A hit can feed a transient CPU job or a promotion into a full GPU slot.
__device__ unsigned index_down(PullMap map,int base,int* tags) {
    auto& s=*map.state;
    unsigned hits=0;
    for (int j=0;j<8;++j) {
        const int id=s.pending[j];
        s.down[j]=-1;
        if (id==-1 || (id>=0 && s.limit && s.exchange[j]>=0)) continue;
        const int key=base+(id>=0?id:-2-id);
        const int slot=-2-map.shadow[key];
        if (unsigned(slot)<unsigned(s.down_slots) && tags[slot]==key) {
            s.down[j]=slot;
            ++hits;
        }
    }
    // Reserve every reader before placing new Downs. All copy blocks
    // run concurrently. A complemented slot denotes the duplicate store.
    for (int j=0;j<8;++j) {
        const int id=s.pending[j];
        if (id>=-1 || s.down[j]>=0) continue;
        int slot;
        bool used;
        do {
            slot=s.down_hand++;
            if (s.down_hand==s.down_slots) s.down_hand=0;
            used=false;
            for (int k=0;k<8;++k) used|=s.down[k]==slot;
        } while (used);
        const int key=base-2-id;
        tags[slot]=key;
        map.shadow[key]=-2-slot;
        s.down[j]=~slot;
    }
    return hits;
}

// The primary directory already marks this batch's hits. Rank a moving
// window of loan slots with the same priorities, keeping hit sources live
// until the gather. Only the first warp participates.
__device__ unsigned ranked_exchanges(PullMap map,int* tags,int base,int per_layer,int rows,
                                     int epoch,unsigned& loads) {
    static_assert(PullMap::routes*PullMap::max_rows<=32);
    auto& s=*map.state;
    const int lane=threadIdx.x, head=s.hand;
    const int id=lane<8*rows?s.pending[lane]:-1;
    const int key=base+id;
    const int x=id>=0?map.shadow[key]:-1;
    const bool hit=unsigned(x)<unsigned(s.limit) && tags[x]==key;
    const unsigned cold=__ballot_sync(0xffffffff,id>=0 && !hit);
    const auto swaps=__popc(__ballot_sync(0xffffffff,hit));
    loads=swaps+__popc(cold);
    __shared__ int order[32];
    if (cold) {
        const int index=(head+lane)%s.limit,tag=tags[index];
        float score=-1.e20f;
        if (tag>=0 && map.shadow[tag]==index) {
            const auto e=map.entries[tag];
            // All current hits were promoted above. Protect their sources.
            if (unsigned(tag-base)<unsigned(per_layer) && e.last>epoch) score=1.e20f;
            else if (e.slot<0) score=e.priority;
        }
        int rank=0;
        #pragma unroll
        for (int i=0;i<32;++i) {
            const float other=__shfl_sync(0xffffffff,score,i);
            rank+=other<score || (other==score && i<lane);
        }
        order[rank]=index;
    }
    __syncwarp();
    if (!lane && cold) s.hand=s.limit+(head+32)%s.limit;
    if (id>=0) {
        const int slot=hit?x:order[__popc(cold&((1u<<lane)-1))];
        const int old=s.exchange[lane];
        tags[slot]=old;
        if (old>=0) map.shadow[old]=slot;
        s.exchange[lane]=hit?slot:~slot;
    }
    return swaps;
}

// Eight warps sample disjoint victims. Entries selected earlier in this
// batch and all current hits are protected. At most 24 of 32 can be busy.
template<bool gates>
__global__ void lookup(PullMap map,int capacity,int base,int per_layer,const int* ids,int stride,
                       int rows,int* slots,bool final_layer,unsigned payload=0) {
    const int j=threadIdx.x/32, lane=threadIdx.x%32;
    int epoch=map.state->rows;
    for (int t=0;t<rows;++t,ids+=stride) {
        const int key=base+ids[j];
        auto& entry=map.entries[key];
        const int found=entry.slot;
        // Transient slots are outside the directory. A host candidate
        // never evicts a reusable expert, even when the GPU takes over.
        const auto mask=gates ? map.state->gate_mask : 0u;
        const bool bypass=(mask&(1u<<j))!=0;
        int slot=bypass ? ~(capacity+__popc(mask&((1u<<j)-1))) : found;
        if (slot<0 && !bypass) {
            slot=(unsigned(map.state->counters.layers)*131u+257u*t+threadIdx.x)%capacity;
            const int old=map.keys[slot];
            float priority=-1.e20f;
            if (old>=0) {
                const auto e=map.entries[old];
                priority=unsigned(old-base)<unsigned(per_layer) && e.last>epoch ? 1.e20f : e.priority;
                #pragma unroll
                for (int i=0;i<8;++i)
                    if (old==base+ids[i]) priority=1.e20f;
            }
            #pragma unroll
            for (int i=16;i;i/=2) {
                float other=__shfl_down_sync(0xffffffff,priority,i);
                int alt=__shfl_down_sync(0xffffffff,slot,i);
                if (other<priority) { slot=alt; priority=other; }
            }
        }
        __syncthreads();
        if (!lane) {
            if (found<0 && !bypass) {
                const int old=map.keys[slot];
                map.state->exchange[8*t+j]=old;
                if (old>=0) map.entries[old].slot=-1;
                entry.slot=slot;
                map.keys[slot]=key;
            }
            const int now=epoch+t+1;
            entry.frequency=1.f+entry.frequency*exp2f(float(entry.last-now)/32.f);
            entry.priority=float(now)+map.state->history*log2f(entry.frequency);
            entry.last=now;
            // Single-row matvec consumes eight slots in route order.
            // Grouped kernels only read the IDs used by the current batch.
            slots[rows==1 ? j : ids[j]]=slot;
            // -1 is a primary hit. Transient rows use -2-id to
            // bypass secondary swaps but keep the original source ID.
            map.state->pending[8*t+j]=bypass ? -2-ids[j] : found<0 ? ids[j] : -1;
        }
        __syncthreads();
    }
    if (j) return;
    auto& s=*map.state;
    auto* tags=map.keys+capacity;
    const int head=s.hand;
    unsigned loads=0,swaps=0;
    // One FIFO pass populates all tags. Only rank a full bank on a cold read.
    if (payload && s.limit>=32 && head>=s.limit) {
        swaps=ranked_exchanges(map,tags+s.down_slots,base,per_layer,rows,epoch,loads);
    } else if (!lane) {
        for (int i=0;i<8*rows;++i) loads+=s.pending[i]>=0;
        if (loads && s.limit) swaps=exchanges(s,map.shadow,tags+s.down_slots,base,8*rows);
        if (payload && s.limit>=32 && s.hand<head) s.hand+=s.limit;
    }
    if (!lane) {
        auto& c=s.counters;
        c.swaps+=swaps;
        c.loads+=loads-swaps;
        if constexpr (!gates) {
            c.packed_bytes+=uint64_t(loads-swaps)*payload;
            c.packed_reuse+=uint64_t(swaps)*payload;
        }
        if constexpr (gates) {
            c.loads+=__popc(map.state->gate_mask);
            if (map.state->down_slots) c.down_hits+=index_down(map,base,tags);
        }
        c.misses+=loads!=0 || (gates && map.state->gate_mask);
        ++c.layers;
        if (final_layer) map.state->rows+=rows;
    }
}

__device__ int loan_words(LoanLayout l,int p) {
    const unsigned bytes=p==0?l.up:p==1?l.down-l.up:l.bytes-l.down;
    return int(bytes/sizeof(uint4));
}

__device__ uint4* loan_address(const PullBank& bank,int x,int p) {
    const unsigned id=x>=0?x:~x;
    const auto l=bank.loan;
    const unsigned start=p==0?0:p==1?l.up:l.down;
    if (id<bank.work_slots)
        return static_cast<uint4*>(bank.work)+(size_t(id)*l.bytes+start)/sizeof(uint4);
    const unsigned loan=id-bank.work_slots;
    auto end=(loan%bank.planes+1)*bank.plane_bytes;
    auto offset=end-size_t(loan/bank.planes+1)*l.bytes+start;
    return static_cast<uint4*>(bank.reserve)+offset/sizeof(uint4);
}

// The host owns the directory for file and pageable sources. Preserve all
// victims on the DMA stream before any cold projections overwrite them.
template<bool restore>
__global__ void move_slots(PullBank bank,SlotMoves moves) {
    const int slot=moves.dst[blockIdx.y], x=moves.exchange[blockIdx.y];
    const int p=blockIdx.z, count=loan_words(bank.loan,p);
    auto* dst=static_cast<uint4*>(bank.memory)+(size_t(p)*bank.capacity+slot)*(bank.span/sizeof(uint4));
    auto* spare=loan_address(bank,x,p);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        if constexpr (restore) dst[i]=spare[i];
        else {
            const auto prior=dst[i];
            if (x>=0) dst[i]=spare[i];
            spare[i]=prior;
        }
    }
}

__device__ uint4* down_address(const PullBank& bank,int slot) {
    return static_cast<uint4*>(bank.work)+(3*bank.work_slots+slot)*(bank.span/sizeof(uint4));
}

// Each DMA-sized read is also the layout conversion. Keep the source in
// the native codec with no page padding or secondary copies in locked RAM.
__global__ void gather_packed(PullMap map,int base,PullBank bank) {
    const int id=map.state->pending[blockIdx.y];
    if (id<0) return;
    const int slot=map.entries[base+id].slot,p=blockIdx.z;
    const int width=bank.packed[p]/sizeof(uint4);
    const auto* src=static_cast<const uint4*>(p==0?bank.gate:p==1?bank.up:bank.down)+size_t(id)*width;
    auto* dst=static_cast<uint4*>(bank.memory)+(size_t(p)*bank.capacity+slot)*(bank.span/sizeof(uint4));
    const int first=threadIdx.x+blockIdx.x*blockDim.x, step=blockDim.x*gridDim.x;
    if (!map.state->limit) {
        for (int i=first;i<width;i+=step) dst[i]=src[i];
        return;
    }
    // The displaced layer can be wider than the incoming projection.
    // Preserve this projection's widest payload, never host-side padding.
    const int x=map.state->exchange[blockIdx.y];
    auto* spare=loan_address(bank,x,p);
    if (x>=0) src=spare;
    for (int i=first;i<loan_words(bank.loan,p);i+=step) {
        const auto prior=dst[i];
        if (i<width) dst[i]=src[i];
        spare[i]=prior;
    }
}

// IDs across speculative rows require one fill before any row can read.
template<bool gates>
__global__ void gather(PullMap map,int base,PullBank bank,const int* slots) {
    const int id=map.state->pending[blockIdx.y];
    if constexpr (gates) if (id<-1) {
        if (blockIdx.z!=2) return;
        const int count=int(bank.span/sizeof(uint4));
        const auto* src=static_cast<const uint4*>(bank.down)+size_t(-2-id)*count;
        auto* dst=static_cast<uint4*>(bank.memory)+(size_t(2)*bank.capacity+(~slots[blockIdx.y]))*count;
        uint4* keep=nullptr;
        if (map.state->down_slots) {
            const int x=map.state->down[blockIdx.y];
            if (x>=0) src=down_address(bank,x);
            else keep=down_address(bank,~x);
        }
        for (int i=threadIdx.x+blockIdx.x*blockDim.x;i<count;i+=blockDim.x*gridDim.x) {
            const auto word=src[i];
            dst[i]=word;
            if (keep) keep[i]=word;
        }
        return;
    }
    if (id<0) return;
    const int slot=map.entries[base+id].slot;
    const int p=blockIdx.z, count=int(bank.span/sizeof(uint4));
    auto* src=static_cast<const uint4*>(p==0?bank.gate:p==1?bank.up:bank.down)+size_t(id)*count;
    if constexpr (gates) if (p==2 && map.state->down_slots) {
        const int x=map.state->down[blockIdx.y];
        if (x>=0) src=down_address(bank,x);
    }
    auto* dst=static_cast<uint4*>(bank.memory)+(size_t(p)*bank.capacity+slot)*count;
    const int first=blockIdx.x*blockDim.x+threadIdx.x, step=blockDim.x*gridDim.x;
    if (!map.state->limit) {
        for (int i=first;i<count;i+=step) dst[i]=src[i];
        return;
    }
    const int x=map.state->exchange[blockIdx.y];
    auto* spare=loan_address(bank,x,p);
    if (x>=0) src=spare;
    for (int i=first;i<count;i+=step) {
        const auto next=src[i], prior=dst[i];
        spare[i]=prior;
        dst[i]=next;
    }
}

using Status=::cuda::atomic_ref<unsigned,::cuda::thread_scope_system>;

// Only true host misses are eligible. Keep enough other work on GPU to
// cover the gate computation. There is at most one outstanding host job.
__global__ void offer(PullMap map,int layer,int capacity,const int* ids,int cap,
                      GateTask* task,const float* x) {
    __shared__ unsigned count;
    if (!threadIdx.x) {
        unsigned cold=0, recent=0;
        for (int j=0;j<8;++j) {
            const int key=layer*256+ids[j], tag=map.shadow[key];
            if (map.entries[key].slot<0 &&
                !(unsigned(tag)<unsigned(map.state->limit) && map.keys[capacity+map.state->down_slots+tag]==key)) {
                cold|=1u<<j;
                if (map.entries[key].last>map.state->rows-4) recent|=1u<<j;
            }
        }
        count=0;
        map.state->gate_mask=0;
        map.state->gate_retry=0;
        // Give one recently reused expert a persistent slot. For one-off
        // misses only the down projection has to cross the link on time.
        cold&=~(recent & -recent);
        const int want=min(cap,__popc(cold));
        if (want>0) {
            const auto status=Status(task->status).load(::cuda::memory_order_acquire);
            if (status==GateTask::done || status==GateTask::idle) {
                ++map.state->counters.gate_batches;
                task->layer=layer;
                for (int j=7;j>=0 && count<unsigned(want);--j) if (cold&(1u<<j)) {
                    task->ids[count]=ids[j];
                    task->picks[count++]=j;
                    map.state->gate_mask|=1u<<j;
                }
                task->count=int(count);
            }
        }
    }
    __syncthreads();
    if (!count) return;
    for (int i=threadIdx.x;i<2048;i+=blockDim.x) task->x[i]=x[i];
    __syncthreads();
    if (!threadIdx.x) Status(task->status).store(GateTask::ready,::cuda::memory_order_release);
}

// Make one irrevocable decision per layer. On a late job the original
// host weights stay authoritative and the normal GPU math proceeds.
__global__ void accept(PullMap map,int* slots,GateTask* task) {
    auto& state=*map.state;
    if (!state.gate_mask) return;
    const auto count=__popc(state.gate_mask);
    if (Status(task->status).load(::cuda::memory_order_acquire)==GateTask::done) {
        state.counters.host_gates+=count;
    } else {
        for (int j=0;j<8;++j) if (slots[j]<0) slots[j]=~slots[j];
        state.counters.late_gates+=count;
        state.gate_retry=state.gate_mask;
        state.gate_mask=0;
    }
}

__global__ void retry(PullMap map,PullBank bank,const int* slots) {
    const int j=blockIdx.y;
    if (!(map.state->gate_retry&(1u<<j))) return;
    const int p=blockIdx.z, count=int(bank.span/sizeof(uint4));
    const auto* src=static_cast<const uint4*>(p?bank.up:bank.gate)+size_t(-2-map.state->pending[j])*count;
    auto* dst=static_cast<uint4*>(bank.memory)+(size_t(p)*bank.capacity+slots[j])*count;
    for (int i=threadIdx.x+blockIdx.x*blockDim.x;i<count;i+=blockDim.x*gridDim.x) dst[i]=src[i];
}

__global__ void finish(PullMap map,const GateTask* task,int* slots,float* gate,float* up) {
    const int k=blockIdx.y;
    if (k>=__popc(map.state->gate_mask)) return;
    const int j=task->picks[k], i=threadIdx.x+blockIdx.x*blockDim.x;
    gate[j*512+i]=task->y[k*2048+i];
    up[j*512+i]=task->y[k*2048+512+i];
    if (!i) slots[j]=~slots[j];
}

// One block per row, directly between the workspace and a mapped slab.
template<bool gather>
__global__ void indexed_rows(const float4* x,const int* rows,float4* y,int stride) {
    const int k=blockIdx.x, other=rows[k];
    for (int i=threadIdx.x;i<stride;i+=blockDim.x)
        y[(gather?k:other)*stride+i]=x[(gather?other:k)*stride+i];
}

}

void gather_gate_inputs(const float* x,const int* rows,int count,float* packed,cudaStream_t stream,int width) {
    indexed_rows<true><<<count,256,0,stream>>>(reinterpret_cast<const float4*>(x),rows,reinterpret_cast<float4*>(packed),width/4);
    cuda::check(cudaGetLastError());
}
void scatter_experts(const float* y,const int* picks,int count,float* routed,cudaStream_t stream,int width) {
    indexed_rows<false><<<count,256,0,stream>>>(reinterpret_cast<const float4*>(y),picks,reinterpret_cast<float4*>(routed),width/4);
    cuda::check(cudaGetLastError());
}


void pull_gates(PullMap map,PullBank bank,int layer,const int* ids,int* slots,bool final_layer,
                GateTask* task,const float* x,cudaStream_t stream) {
    const int base=layer*256;
    const int capacity=bank.capacity-bank.transient;
    offer<<<1,256,0,stream>>>(map,layer,capacity,ids,bank.transient,task,x);
    lookup<true><<<1,256,0,stream>>>(map,capacity,base,256,ids,0,1,slots,final_layer);
    gather<true><<<dim3(24,8,3),256,0,stream>>>(map,base,bank,slots);
    accept<<<1,1,0,stream>>>(map,slots,task);
    retry<<<dim3(24,8,2),256,0,stream>>>(map,bank,slots);
    cuda::check(cudaGetLastError());
}

void finish_gates(PullMap map,const GateTask* task,int* slots,float* gate,float* up,cudaStream_t stream) {
    finish<<<dim3(2,GateTask::capacity),256,0,stream>>>(map,task,slots,gate,up);
    cuda::check(cudaGetLastError());
}

void move_experts(PullBank bank,SlotMoves moves,int count,cudaStream_t stream) {
    move_slots<false><<<dim3(24,count,3),256,0,stream>>>(bank,moves);
    cuda::check(cudaGetLastError());
}

void restore_experts(PullBank bank,SlotMoves moves,int count,cudaStream_t stream) {
    move_slots<true><<<dim3(24,count,3),256,0,stream>>>(bank,moves);
    cuda::check(cudaGetLastError());
}

void pull_experts(PullMap map,PullBank bank,int layer,int per_layer,const int* ids,int stride,
                  int rows,int* slots,bool final_layer,cudaStream_t stream) {
    int base=layer*per_layer;
    const unsigned payload=bank.packed[0]+bank.packed[1]+bank.packed[2];
    lookup<false><<<1,256,0,stream>>>(map,bank.capacity-bank.transient,base,per_layer,ids,stride,rows,slots,final_layer,payload);
    const dim3 tiles(24,8*rows,3);
    if (payload) gather_packed<<<tiles,256,0,stream>>>(map,base,bank);
    else gather<false><<<tiles,256,0,stream>>>(map,base,bank,nullptr);
    cuda::check(cudaGetLastError());
}
}
