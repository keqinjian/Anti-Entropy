#pragma once

#include "backends/workspace.hpp"
#include "device.hpp"
#include "draft_ops.cuh"
#include "draft_pack.hpp"

namespace ae::flash::detail {

// The last stage owns the RT weights and an independent dense KV sequence.
// Its projections reuse that stage's idle working buffers after each tile.
struct DraftLayer {
    using Matrix=gpu::Matrix;
    using Byte=gpu::Byte;
    std::size_t bytes=0,dense_bytes,expert_bytes;
    Byte *dense,*bank,*subhead;
    const Byte** directory;
    int* vocab;
    float *residual,*keys,*values,*partials,*scores;
    float2* head_norms;
    const float *norm_e,*norm_h,*qnorm,*knorm;
    Matrix fc_e,fc_h,q,k,v,o,router,gain,head;
    std::array<Matrix,3> shared,routed;
    gpu::Branch attention,mlp,readout;

    // The guide lives only until another sequence, prefill or restore
    // touches the tail stage. Rejected rows are never read.
    const bool guided;
    unsigned guide_rows=0;

    bool guide(cudaStream_t stream,Matrix full,const float* hidden,float* out,unsigned row) const {
        static_assert((vocabulary-gpu::guide_prefix)%gpu::guide_ways==0);
        if (row>=guide_rows || (full.code!=gpu::Code::Q6 && full.code!=gpu::Code::Q6Head &&
                              full.code!=gpu::Code::Q6Split)) return false;
        gpu::guided_head(stream,full,scores+row*full.out,hidden,out);
        return true;
    }

    DraftLayer(const DraftPack& pack,Matrix full,const qwen::Plan& plan,std::byte* storage=nullptr)
        : guided(plan.flash_packed_experts && plan.flash_rt_max_proposals==2) {
        const auto context=plan.context;
        const auto& last=pack.dense.tensors.back();
        dense_bytes=last.offset+last.bytes;
        expert_bytes=pack.experts.count*pack.experts.stride;
        WorkspaceCursor take{storage,bytes};
        take(dense,dense_bytes);
        take(bank,expert_bytes);
        take(directory,pack.experts.count);
        take(vocab,pack.vocab.size());
        // Both the budget pass and the live arena use the same layout.
        // Resident one-step verification can index the target rows directly
        // too. Ownership is known before partitioning, unlike stage sizes.
        const bool index=plan.codec_policy==CodecPolicy::phase && full.code==gpu::Code::Q6 &&
                         (plan.mtp==2 || (plan.graph && plan.prefix_cache));
        take(subhead,index ? 0 : pack.vocab.size()*full.stride);
        take(head_norms,index && plan.matmul==MatmulMode::flash_iq ? full.out : 0);
        take(keys,context*512);
        take(values,context*512);
        take(partials,gpu::draft_partials(context));
        take(scores,(1+plan.mtp)*full.out);
        take(residual,std::min(context,Accelerator::draft_tile)*4*width);
        if (!storage) return;

        // DraftPack has checked every shape, type, index and file extent.
        auto matrix=[](const Tensor& t,const Byte* ptr) {
            using gpu::Code;
            const auto type=t.type=="BF16" ? Code::BF16 : t.type=="Q4_0" ? Code::Q4_0 : Code::Q8;
            return Matrix{type,int(t.dims[0]),int(t.dims[1]),int(t.bytes/t.dims[1]),ptr};
        };
        auto mat=[&](const std::string& name) {
            const auto& t=pack.dense.at(name+".weight");
            return matrix(t,dense+t.offset);
        };
        auto norm=[&](const std::string& name) {
            return reinterpret_cast<const float*>(dense+pack.dense.at(name+".weight").offset);
        };
        auto branch=[&](const std::string& name,bool last=false) {
            return gpu::Branch{mat(name+".input_mix_weight_down"),mat(name+".input_mix_weight_up"),
                               last ? Matrix{} : mat(name+".block_inject_weight"),norm(name+".hc_norm")};
        };
        norm_e=norm("pre_fc_norm_embedding");
        norm_h=norm("pre_fc_norm_hidden");
        fc_e=mat("fc_embedding");
        fc_h=mat("fc_hidden");
        attention=branch("attn_hyper_connection");
        mlp=branch("mlp_hyper_connection");
        readout=branch("hyper_connection_mixer",true);
        q=mat("self_attn.q_proj");
        k=mat("self_attn.k_proj");
        v=mat("self_attn.v_proj");
        o=mat("self_attn.o_proj");
        qnorm=norm("self_attn.q_norm");
        knorm=norm("self_attn.k_norm");
        router=mat("mlp.gate");
        gain=mat("mlp.shared_expert_gate");
        shared={mat("mlp.shared_expert.gate_proj"),mat("mlp.shared_expert.up_proj"),
                mat("mlp.shared_expert.down_proj")};
        const auto expert=pack.experts[0];
        for (int i=0;i<3;++i) routed[i]=matrix(expert[i],nullptr);
        head=full;
        if (vocab) {
            head.out=int(pack.vocab.size());
            head.weights=subhead;
        }
    }
};
} // namespace ae::flash::detail
