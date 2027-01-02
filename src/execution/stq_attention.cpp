#include "execution/stq_attention.hpp"
#include "execution/stq_weights.hpp"
#include "execution/qwen_recovery.hpp"
#include <cstdlib>

namespace ae::stq {
namespace {
constexpr int max_trial_rows=8;
bool enabled(const char* name,bool fallback=false) {
    const char* flag=std::getenv(name);
    return flag ? std::string_view(flag)=="1" : fallback;
}
struct Recurrent {
    std::string qkv,gate,beta,alpha,output;
    const float *conv,*decay,*bias,*norm;
};
struct Sparse {
    std::string q,k,v,iq,ik,output;
    qwen::Qsa norms{};
};
qwen::Request sequence(int context,int rows) {
    qwen::Request r;
    r.context=context;
    r.window=rows;
    return r;
}
}

struct Attention::Impl {
    Weights& weights;
    qwen::Context state;
    int capacity;
    bool block_gdn=enabled("AE_STQ_GDN_BLOCK") && cuda::gdn_block_supported();
    bool join_qsa=enabled("AE_STQ_QSA_JOIN");
    bool dense_trials=enabled("AE_STQ_DENSE_TRIAL",true);
    size_t delta_bytes,phase_bytes;
    cuda::Buffer storage,workspace,journal;
    qwen::JointTape tape;
    cuda::GdnCarry carry{};
    std::unique_ptr<cuda::Buffer> saved;
    std::array<Recurrent,qwen::blocks-qwen::blocks/4> recurrent;
    std::array<Sparse,qwen::blocks/4> sparse;
    float *q,*attn,*ba,*scratch,*packed;

    Impl(Weights& w,const qwen::Request& r)
        : weights(w),state(r,{}),capacity(int(cuda::gdn_scratch_rows(r.window))),
          delta_bytes(sizeof(float)*(size_t(r.window)*(64+2048)+size_t(capacity)*cuda::gdn_prefill_floats)),
          phase_bytes(std::max(delta_bytes,state.scratch_bytes+(join_qsa?delta_bytes:0))),
          storage(state.bytes),workspace(phase_bytes+sizeof(float)*size_t(r.window)*(12288+4096)),
          journal(r.window>=2?qwen::JointTape(state,max_trial_rows,false).bytes:0),
          tape(state,max_trial_rows,false,journal.data()) {
        state=qwen::Context(r,{}, {},storage.data(),nullptr,workspace.data());
        state.ple=nullptr; // STQ Input owns and repairs its own PLE history.
        // PLE is external here. Reuse its journal slot for the device count.
        // The per-layer pitch must stay fixed across 8 -> 4 -> 1 transitions.
        if (tape.ple && enabled("AE_STQ_GDN_DEFER",true)) {
            carry={tape.updates,reinterpret_cast<int*>(tape.ple),tape.pitch-1};
            cuda::check(cudaMemsetAsync(carry.pending,0,sizeof(int),nullptr));
        }
        // GDN and the QSA selector run on separate layers. Share their
        // scratch and reserve disjoint K/V packing space only for join.
        q=reinterpret_cast<float*>(workspace.data()+phase_bytes);
        attn=q+r.window*12288;
        ba=workspace.data<float>();
        scratch=ba+r.window*64;
        packed=scratch+capacity*cuda::gdn_prefill_floats;
        for (int i=0;i<qwen::blocks;++i) {
            const auto p="blk."+std::to_string(i)+".";
            if (i%4!=3) {
                recurrent[i-i/4]={p+"attn_qkv.weight",p+"attn_gate.weight",p+"ssm_beta.weight",
                    p+"ssm_alpha.weight",p+"ssm_out.weight",w.get(p+"ssm_conv1d.weight"),
                    w.get(p+"ssm_a"),w.get(p+"ssm_dt.bias"),w.get(p+"ssm_norm.weight")};
            } else {
                auto& a=sparse[i/4];
                a={p+"attn_q.weight",p+"attn_k.weight",p+"attn_v.weight",
                   p+"indexer.q_proj.weight",p+"indexer.k_proj.weight",p+"attn_output.weight"};
                a.norms.nq=w.get(p+"attn_q_norm.weight");
                a.norms.nk=w.get(p+"attn_k_norm.weight");
                if (state.pages) {
                    a.norms.inq=w.get(p+"indexer.q_norm.weight");
                    a.norms.ink=w.get(p+"indexer.k_norm.weight");
                }
            }
        }
        state.initialize(nullptr);
        cuda::check(cudaStreamSynchronize(nullptr));
    }

    void delta(int index,int n,const float* x,float* out,cudaStream_t s,bool trial) {
        const auto& a=recurrent[index];
        auto& r=state.gdn[index];
        // Separate pack projections write the GDN layout directly.
        weights.pair(a.qkv,a.gate,x,q,q+8192,n,s,12288);
        weights.pair(a.beta,a.alpha,x,ba,ba+32,n,s,64);
        // A packed projection already rounds the input to FP16. Do it in
        // the GDN epilogue and avoid writing and reloading a full FP32 panel.
        const bool half=n>8 && (n%4096==0 || n%4096>8);
        if (carry.pending && (trial || n==1)) {
            auto local=carry;
            local.records+=index*carry.pitch;
            cuda::gdn_carry(q,ba,a.conv,a.decay,a.bias,a.norm,r.history,r.state,attn,n,local,s);
            if (!trial && index+1==tape.deltas) cuda::check(cudaMemsetAsync(carry.pending,0,sizeof(int),s));
        } else if (trial) {
            cuda::GdnLanes lanes{{r.history},{r.state}};
            cuda::gdn_verify(q,ba,a.conv,a.decay,a.bias,a.norm,lanes,attn,1,n,
                             tape.updates+index*(n-1),s);
        } else if (n==1)
            cuda::gdn(q,ba,a.conv,a.decay,a.bias,a.norm,r.history,r.state,attn,s);
        else
            cuda::gdn_prefill(q,ba,a.conv,a.decay,a.bias,a.norm,r.history,r.state,attn,n,s,scratch,capacity,
                              half?packed:nullptr,block_gdn);
        if (half) weights.mul_half(a.output,packed,out,n,s);
        else weights.mul(a.output,attn,out,n,s);
    }

    void attend(int layer,int pos,int n,const float* x,float* out,cudaStream_t s,const int* device_pos,bool trial) {
        const auto& a=sparse[layer/4];
        // K/V borrow the unused end of the QKVZ slab.
        auto* k=q+8192*n;
        auto* v=k+512*n;
        weights.mul(a.q,x,q,n,s);
        weights.pair(a.k,a.v,x,k,v,n,s,0);
        const auto& norm=a.norms;
        auto* ik=trial && state.pages ? tape.keys+(layer/4)*tape.pitch*cuda::qsa_pool_width : state.index_k;
        auto lane=state.attention_lane(norm,layer,device_pos,0,ik);
        lane.position=pos;
        if (state.pages) {
            // No query can discard a pool yet. Keep projected keys (including
            // the trial journal) so later sparse windows can see this prefix.
            if (dense_trials && (trial || !device_pos) && pos+n<=cuda::qsa_dense_limit) {
                weights.mul(a.ik,x,ik,n,s);
                lane.index.q=nullptr;
                lane.index.capacity=cuda::qsa_dense_limit;
            } else weights.pair(a.iq,a.ik,x,state.index_q,ik,n,s,0);
            auto* join=reinterpret_cast<float*>(workspace.data()+state.scratch_bytes);
            cuda::qsa_indexed(q,k,v,norm.nq,norm.nk,attn,lane,n,s,
                              {join,phase_bytes-state.scratch_bytes,join_qsa && layer>=8});
        } else {
            cuda::qsa_batch(q,k,v,norm.nq,norm.nk,lane.keys,lane.values,attn,pos,n,s,state.partials,device_pos);
        }
        weights.mul(a.output,attn,out,n,s);
    }
};

Attention::Attention(Weights& w,int context,int rows)
    : impl_(std::make_unique<Impl>(w,sequence(context,rows))) {}
Attention::~Attention()=default;

bool Attention::dense_trial(int pos,int rows) const {
    return impl_->dense_trials && impl_->state.pages && pos+rows<=cuda::qsa_dense_limit;
}

void Attention::forward(int layer,int pos,int n,const float* x,float* out,cudaStream_t s,
                        const int* device_pos,bool trial) {
    if (trial && !layer) {
        if (n<2 || n>max_trial_rows) throw std::invalid_argument("STQ verification requires 2 to 8 rows");
        impl_->tape.save_tail(impl_->state,0,n,s);
    } else if (!layer && n>1 && impl_->carry.pending) {
        cuda::gdn_drain_window(impl_->state.gdn->history,impl_->carry,impl_->tape.deltas,s);
    }
    if (layer%4==3) impl_->attend(layer,pos,n,x,out,s,device_pos,trial);
    else impl_->delta(layer-layer/4,n,x,out,s,trial);
}

void Attention::append_last(int pos,int n,const float* x,cudaStream_t s) {
    auto& a=*impl_;
    const auto& last=a.sparse.back();
    auto lane=a.state.attention_lane(last.norms,qwen::blocks-1,nullptr);
    auto* k=a.q;
    auto* v=k+n*512;
    a.weights.mul(last.k,x,k,n,s);
    a.weights.mul(last.v,x,v,n,s);
    if (a.state.pages) a.weights.mul(last.ik,x,a.state.index_k,n,s);
    cuda::qsa_append(k,v,last.norms.nk,lane.keys,lane.values,lane.index,pos,n,s,lane.storage);
}

void Attention::settle(int pos,int kept,cudaStream_t s,int rows) {
    auto& a=*impl_;
    if (kept<rows) a.tape.repair(a.state,0,pos,rows,kept,s);
    if (a.carry.pending) {
        cuda::gdn_defer_window(a.state.gdn->history,a.carry,a.tape.deltas,kept-1,s);
    } else if (kept>1) {
        cuda::GdnPrefix prefix{};
        prefix.history[0]=a.state.gdn->history;
        prefix.accepted[0]=kept-1;
        cuda::gdn_commit(prefix,a.tape.updates,a.tape.deltas,1,rows,s);
    }
}

void Attention::clear(cudaStream_t s) {
    impl_->state.reset(s);
    if (impl_->carry.pending) cuda::check(cudaMemsetAsync(impl_->carry.pending,0,sizeof(int),s));
}

// KV and completed index groups are append-only. Replay overwrites rejected
// positions. Only GDN and each unfinished four-token pool need a snapshot.
void Attention::checkpoint(cudaStream_t s) {
    auto& a=*impl_;
    if (a.carry.pending) cuda::gdn_drain_window(a.state.gdn->history,a.carry,a.tape.deltas,s);
    if (!a.saved) a.saved=std::make_unique<cuda::Buffer>(a.state.recurrent_bytes);
    cuda::check(cudaMemcpyAsync(a.saved->data(),a.storage.data(),a.state.recurrent_bytes,cudaMemcpyDeviceToDevice,s));
}

void Attention::restore(cudaStream_t s) {
    auto& a=*impl_;
    if (!a.saved) throw std::logic_error("missing STQ attention checkpoint");
    if (a.carry.pending) cuda::check(cudaMemsetAsync(a.carry.pending,0,sizeof(int),s));
    cuda::check(cudaMemcpyAsync(a.storage.data(),a.saved->data(),a.state.recurrent_bytes,cudaMemcpyDeviceToDevice,s));
}
} // namespace ae::stq
