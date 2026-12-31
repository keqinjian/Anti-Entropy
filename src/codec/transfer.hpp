#pragma once
#include "codec/transfer_mode.hpp"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <type_traits>

namespace ae::codec {
struct Endpoint {
    int device;
    cudaStream_t stream;
};

// Reuse only for one directed link and tensor family in a single migration.
struct TransferProfile {
    TransferMode choice=TransferMode::adaptive;
};

struct Transfer {
    std::size_t bytes; // Original bytes.
    std::size_t wire;  // Payload per direction, including packet headers.
};

// count is in FP32 words, capacity in bytes. Both streams and the existing
// cudaMallocHost bridge are exclusively borrowed until return. Packed mode
// requires host mapping under UVA. Both streams are drained before reuse.
Transfer transfer_fp32(float* dst,const float* src,std::size_t count,Endpoint to,Endpoint from,
                       void* pinned,std::size_t capacity,TransferMode mode,TransferProfile* profile=nullptr);

// One directed state migration. Small metadata and opaque structs keep their
// original byte layout. Only complete float arrays are candidates for coding.
struct Handoff {
    Endpoint to,from;
    void* bridge;
    std::size_t capacity;
    TransferMode mode;
    Transfer totals{};
    TransferProfile profile{};

    void copy_bytes(void* dst,const void* src,std::size_t bytes);

    template<class T>
    void operator()(T* dst,const T* src,std::size_t count) {
        if constexpr (std::is_same_v<T,float>) {
            if (mode!=TransferMode::serial && count>=1024*1024) {
                const auto part=transfer_fp32(dst,src,count,to,from,bridge,capacity,mode,&profile);
                totals.bytes+=part.bytes;
                totals.wire+=part.wire;
                return;
            }
        }
        copy_bytes(dst,src,count*sizeof(T));
    }
};
}
