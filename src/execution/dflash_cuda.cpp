#include "execution/dflash_cuda.hpp"
#include "execution/dflash_cuda.cuh"
#include "execution/dflash.hpp"

namespace ae::draft {
DFlashCuda::DFlashCuda(const stq::Container& file,int ordinal,bool screen_head,bool host_tables) {
    DFlash m(file);
    df::Source s{};
    s.host_tables=host_tables;
    s.fc=m.tensor("fc.weight",{2048,10240},true);
    s.norm=m.tensor("hidden_norm.weight",{2048});
    s.final=m.tensor("norm.weight",{2048});
    s.selector=m.tensor("candidate_selector.hidden_projection.weight",{256,2048});
    s.previous=m.predecessor_; s.next=m.successor_;
    s.head=m.logits_; s.scales=m.scales_; s.embed=m.embed_;
    s.mask=m.mask_; s.eps=m.eps_; s.theta=m.theta_;
    if (unsigned(s.mask)>=248320) throw std::runtime_error("unexpected DFlash mask ID");
    for (int i=0;i<5;++i) {
        auto p="layers."+std::to_string(i)+".";
        auto side=[&](std::string norm,std::string conv) {
            return df::Side{m.tensor(p+norm+".weight",{2048}),
                            m.tensor(p+conv+".kernel_projection.weight",{512,2048}),
                            m.tensor(p+conv+".base_kernel",{2,2,2048})};
        };
        auto mat=[&](std::string name,int n,int k=2048) {
            return m.tensor(p+name+"_proj.weight",{n,k},true);
        };
        s.layers[i]={side("input_layernorm","attention_conv"),
                     side("post_attention_layernorm","mlp_conv"),
                     mat("self_attn.q",2048),mat("self_attn.k",256),mat("self_attn.v",256),
                     mat("self_attn.o",2048),m.tensor(p+"self_attn.q_norm.weight",{128}),
                     m.tensor(p+"self_attn.k_norm.weight",{128}),
                     mat("mlp.gate",6144),mat("mlp.up",6144),mat("mlp.down",2048,6144)};
    }
    state_=create(s,ordinal,screen_head);
}
}
