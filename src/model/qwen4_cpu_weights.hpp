#pragma once

#include "model/qwen4_profile.hpp"
#include "model/qwen_text.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

namespace ae::qwen {

// Non-owning view of one original tensor in its validated GGUF shard.
// Model and its descriptors must remain alive and unchanged.
struct CpuTensor {
    const Container* owner=nullptr;
    const Tensor* tensor=nullptr;
    std::uint64_t row_bytes=0,matrix_bytes=0; // matrix_bytes = one expert when rank 3
    static constexpr auto not_core=std::numeric_limits<std::uint64_t>::max();
    // Offset in the optional packed original-code core arena; no padding
    // or allocation is applied by the binder. Streamable tables/experts
    // have not_core, irrespective of their original shard offsets.
    std::uint64_t core_offset=not_core;
    // Independently optional packed arena for complete routed expert banks.
    // Never includes core or embedding/PLE tables.
    std::uint64_t routed_offset=not_core;
    explicit operator bool() const { return tensor!=nullptr; }
};
struct CpuMixer {
    CpuTensor norm,down,up;
};
struct CpuGdn {
    CpuTensor qkv_gate,beta_alpha,conv,decay,bias,norm;
};
struct CpuQsa {
    CpuTensor q,k,v,qnorm,knorm,iq,ik,inq,ink;
};
struct CpuPle {
    CpuTensor table,key,value,norm_key,norm_query,norm_conv,conv;
    std::optional<PleIndex> index;
};
struct CpuLayer {
    CpuMixer attn,ffn;
    bool sparse=false;
    CpuGdn recurrent;
    CpuQsa attention;
    CpuTensor projection,router,shared_router;
    std::array<CpuTensor,3> experts,shared; // gate, up, down
};
struct CpuWeightBytes {
    // Raw required payload only, not a full resident RAM/scratch plan.
    // Keep streamable large tables and experts separate from core + output.
    std::uint64_t core=0,input_table=0,ple_table=0,routed=0,required=0,unused=0;
    std::uint64_t max_expert_bytes=0; // one gate/up/down triplet, any layer
    std::uint64_t max_row_bytes=0; // any required encoded row, including full vectors
};
struct CpuWeights {
    std::string_view variant;
    unsigned context=0;
    CpuTensor input,output;
    CpuMixer head;
    CpuPle ple;
    std::array<CpuLayer,blocks> layers;
    CpuWeightBytes storage;
    // Enumerated exactly once in packed core_offset order, sums to storage.core.
    // A caller can fill a single optional resident compressed arena without
    // walking every layer or rebuilding an owner/name map.
    std::vector<CpuTensor> core_tensors;
    // Original rank-three expert banks, once each, in routed_offset order.
    // Their sum is exactly storage.routed; no implicit allocation.
    std::vector<CpuTensor> routed_tensors;
};

// Bind the existing Qwen4 35B text layouts (UD-Q6_K_XL / UD-IQ3_XXS)
// from a read_model-validated Model. Check all tensors required for this
// context, including exact native encodings and PLE index ranges. Context
// <=2048 does not require indexer tensors. Ignore NextN and unrelated tensors;
// tokenizer and vision execution are outside this weight binding. No tensor
// payload, decoded matrix, GPU resource or operator workspace is allocated.
CpuWeights bind_cpu_weights(const Model&,unsigned context);

} // namespace ae::qwen
