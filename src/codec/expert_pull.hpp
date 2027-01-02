#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace ae::codec {
// Caller-owned, contiguous mirrors. Only the directory moves at a phase
// boundary. Resident panels keep their addresses across all requests.
struct PullMap {
    struct Entry { int slot, last; float frequency, priority; };
    struct Counters {
        uint64_t loads, misses, layers, swaps, host_gates, late_gates, gate_batches, down_hits;
        uint64_t packed_bytes, packed_reuse;
    };

    static constexpr int routes=8, max_rows=3;
    struct State {
        Counters counters;
        int rows, pending[routes*max_rows];
        int limit, hand, exchange[routes*max_rows];
        unsigned gate_mask, gate_retry;
        int down_slots, down_hand, down[routes];
        float history; // rows of recency worth one doubling of frequency
    };
    State* state;
    Entry* entries;
    int* shadow;
    int* keys; // Directory for the bank followed by one tag per possible loan.

    static constexpr size_t bytes(int experts,int slots) {
        return sizeof(State)+experts*sizeof(Entry)+(slots+2*experts)*sizeof(int);
    }

    PullMap(void* start,int experts)
        : state(static_cast<State*>(start)), entries(reinterpret_cast<Entry*>(state+1)),
          shadow(reinterpret_cast<int*>(entries+experts)),keys(shadow+experts) {}
};

// A secondary slot holds an evicted compressed expert in three consecutive
// panels. Swap it back without a host read. Resolve all addresses before
// the copy grid starts, including collisions within one verification batch.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned exchanges(PullMap::State& s,int* shadow,int* tags,int base,int count) {
    unsigned swaps=0;
    for (int i=0;i<count;++i) {
        if (s.pending[i]<0) continue;
        int key=base+s.pending[i], old=s.exchange[i];
        int candidate=shadow[key];
        bool hit=unsigned(candidate)<unsigned(s.limit) && tags[candidate]==key;
        for (;;) {
            if (!hit) {
                if (s.hand>=s.limit) s.hand=0;
                candidate=s.hand++;
            }
            bool used=false;
            for (int j=0;j<i;++j) {
                int x=s.exchange[j];
                if (s.pending[j]>=0 && (x>=0?x:~x)==candidate) used=true;
            }
            if (!used) break;
            hit=false;
        }
        // A nonnegative index denotes a swap. A complemented one fills
        // from host while the displaced slot takes the same path to KV.
        s.exchange[i]=hit?candidate:~candidate;
        tags[candidate]=old;
        if (old>=0) shadow[old]=candidate;
        swaps+=hit;
    }
    return swaps;
}

struct SlotMoves {
    int dst[PullMap::routes*PullMap::max_rows], exchange[PullMap::routes*PullMap::max_rows];
};

// Byte offsets of Up and Down inside one borrowed expert. Gate starts
// at zero. A loan can pack projections more tightly than the compute bank.
struct LoanLayout {
    unsigned up,down,bytes;
    static constexpr LoanLayout uniform(unsigned span) { return {span,2*span,3*span}; }
};

// One bank contains gate, up and down at equal byte strides. The source
// projections are CUDA-mapped host memory. IDs are unique within each row.
struct PullBank {
    void* memory;
    int capacity;
    size_t span;
    const void *gate,*up,*down;
    void* reserve;
    size_t plane_bytes;
    unsigned planes;
    void* work;
    unsigned work_slots;
    int transient=0;
    // A mixed GGUF has tightly packed source rows and a padded device bank.
    unsigned packed[3]={};
    LoanLayout loan=LoanLayout::uniform(unsigned(span));
};

// The CPU only writes raw FP32 dot products. Activation and down remain
// on device. Slots are recycled by release/acquire across the mapped page.
struct alignas(64) GateTask {
    enum : unsigned { idle, ready, done, disabled };
    static constexpr unsigned capacity=4;
    unsigned status;
    int layer, count, ids[capacity], picks[capacity];
    alignas(64) float x[2048], y[capacity*2048];
};
void pull_gates(PullMap,PullBank,int layer,const int* ids,int* slots,bool final_layer,
                GateTask*,const float* x,cudaStream_t);
void finish_gates(PullMap,const GateTask*,int* slots,float* gate,float* up,cudaStream_t);
// Sparse, full-precision transfers between workspace rows and mapped host
// memory. Indices, packed inputs and routed outputs live in the host slab.
void gather_gate_inputs(const float* x,const int* rows,int count,float* packed,cudaStream_t,int width=2048);
void scatter_experts(const float* y,const int* picks,int count,float* routed,cudaStream_t,int width=2048);
void move_experts(PullBank,SlotMoves,int count,cudaStream_t);
void restore_experts(PullBank,SlotMoves,int count,cudaStream_t);
void pull_experts(PullMap,PullBank,int layer,int per_layer,const int* ids,int row_stride,int rows,
                  int* slots,bool final_layer,cudaStream_t);
}
