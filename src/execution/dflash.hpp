#pragma once

#include "core/read_view.hpp"
#include "codec/fp16.hpp"
#include "model/stq.hpp"
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <span>

namespace ae::draft {

// FP32 reference for the Q8_0/BF16 Qwen4 DFlash2 pack. A call owns no
// committed state: the caller supplies only verified target features.
class DFlash {
    friend class DFlashCuda;
    using Vec=std::vector<float>;
    using Rows=std::span<const float>;
    using Bytes=const std::byte*;
    static constexpr int width=2048, head=128, kv=256, vocab=248320, block=8;
    static constexpr int rank=256, top=16, ff=6144, group=16;
    static constexpr int groups=width/group;
    struct Map {
        stq::Section part;
        ReadView data;
        Map(const stq::Container& file,const char* name):part(file.at(name)),
            data(BinaryFile(file.path()),part.offset,part.bytes) {}
        Bytes at(uint64_t offset,uint64_t bytes) const {
            if (offset>part.bytes || bytes>part.bytes-offset)
                throw std::runtime_error("DFlash tensor outside section");
            return data.data()+offset;
        }
    };
    Map model_,embedding_,output_;
    Bytes embed_,logits_,scales_,predecessor_,successor_;
    nlohmann::json tensors_;
    int mask_;
    float eps_,theta_;

    template<class T> static T load(Bytes p) {
        T x;
        std::memcpy(&x,p,sizeof(T));
        return x;
    }
    static float bf(Bytes p) { return std::bit_cast<float>(uint32_t(load<uint16_t>(p))<<16); }
    static float scale(Bytes p) {
        return fp16::scale(load<uint16_t>(p));
    }
    Bytes tensor(const std::string& name,std::initializer_list<int> shape,bool q8=false) const {
        auto& t=tensors_.at(name);
        auto count=std::accumulate(shape.begin(),shape.end(),size_t(1),std::multiplies<>{});
        size_t bytes=q8?count/32*34:count*2;
        if (t.at("type")!=(q8?"Q8_0":"BF16") || t.at("bytes")!=bytes ||
            t.at("shape")!=std::vector<int>(shape))
            throw std::runtime_error("unexpected DFlash tensor format: "+name);
        return model_.at(t.at("offset").get<uint64_t>(),bytes);
    }
    static void unpack(Bytes src,float* dst,int cols,bool q8) {
        if (!q8) {
            for (int i=0;i<cols;++i) dst[i]=bf(src+2*i);
            return;
        }
        for (int i=0;i<cols;i+=32,src+=34) {
            auto s=scale(src);
            for (int j=0;j<32;++j) dst[i+j]=s*float(int8_t(src[2+j]));
        }
    }
    static float dot(const float* x,const float* w,int n) {
        float s=0;
        for (int i=0;i<n;++i) s+=x[i]*w[i];
        return s;
    }
    Vec project(const std::string& name,Rows x,int in,int out,bool q8=true) const {
        int n=int(x.size()/in);
        auto w=tensor(name+".weight",{out,in},q8);
        Vec y(n*out),row(in);
        for (int i=0;i<out;++i) {
            unpack(w,row.data(),in,q8);
            w+=q8?in/32*34:in*2;
            for (int j=0;j<n;++j) y[j*out+i]=dot(x.data()+j*in,row.data(),in);
        }
        return y;
    }
    void norm(const std::string& name,Vec& x,int dim=width) const {
        auto w=tensor(name+".weight",{dim});
        for (size_t i=0;i<x.size();i+=dim) {
            float* row=x.data()+i;
            float s=1/std::sqrt(dot(row,row,dim)/dim+eps_);
            for (int k=0;k<dim;++k) row[k]*=s*bf(w+k*2);
        }
    }
    void rotate(Vec& x,int first,int stride) const {
        for (int i=0;i<head/2;++i) {
            float freq=std::pow(theta_,-2.f*i/head);
            for (size_t t=0;t<x.size();t+=stride) {
                float phase=(first+int(t/stride))*freq;
                float c=std::cos(phase),s=std::sin(phase);
                for (int h=0;h<stride;h+=head) {
                    float* r=x.data()+t+h+i;
                    float a=*r,b=r[head/2];
                    *r=c*a-s*b;
                    r[head/2]=s*a+c*b;
                }
            }
        }
    }
    Vec attention(const std::string& name,Rows ctx,Rows x,int first) const {
        Vec all(ctx.begin(),ctx.end());
        all.insert(all.end(),x.begin(),x.end());
        Vec k=project(name+"k_proj",all,width,kv),v=project(name+"v_proj",all,width,kv);
        Vec q=project(name+"q_proj",x,width,width);
        norm(name+"k_norm",k,head);
        norm(name+"q_norm",q,head);
        int n=int(ctx.size()/width);
        rotate(k,first,kv);
        rotate(q,first+n,width);
        Vec y(block*width),scores(n+block);
        for (int t=0;t<block;++t) for (int h=0;h<width/head;++h) {
            int dst=t*width+h*head,src=h/(width/kv)*head;
            int hi=n+t+1,lo=std::max(0,hi-2048);
            for (int j=lo;j<hi;++j)
                scores[j]=dot(q.data()+dst,k.data()+j*kv+src,head)/std::sqrt(float(head));
            float mx=*std::max_element(scores.begin()+lo,scores.begin()+hi),total=0;
            for (int j=lo;j<hi;++j) {
                float p=std::exp(scores[j]-mx);
                total+=p;
                for (int c=0;c<head;++c) y[dst+c]+=p*v[j*kv+src+c];
            }
            for (int c=0;c<head;++c) y[dst+c]/=total;
        }
        return project(name+"o_proj",y,width,width);
    }
    void layer(const std::string& name,Rows ctx,Vec& x,int first,bool mlp) const {
        auto conv=name+(mlp?"mlp_conv.":"attention_conv.");
        Vec z=x;
        norm(name+(mlp?"post_attention_layernorm":"input_layernorm"),z);
        auto dyn=project(conv+"kernel_projection",z,width,groups*4,false);
        auto base=tensor(conv+"base_kernel",{2,2,width});
        // Both input and output filters are conditioned on this row's
        // normalized residual. Walk backwards to keep the previous row intact.
        auto filter=[&](int side) {
            for (int t=block-1;t>=0;--t) for (int c=0;c<width;++c) {
                int j=t*width+c;
                auto coeff=[&](int delay) {
                    int tap=side*2+delay;
                    return bf(base+2*(tap*width+c))+dyn[(4*t+tap)*groups+c/group];
                };
                z[j]=z[j]*coeff(0)+(t?z[j-width]*coeff(1):0.f);
            }
        };
        filter(0);
        if (mlp) {
            auto g=project(name+"mlp.gate_proj",z,width,ff);
            auto u=project(name+"mlp.up_proj",z,width,ff);
            for (size_t i=0;i<g.size();++i) g[i]=g[i]*u[i]/(1+std::exp(-g[i]));
            z=project(name+"mlp.down_proj",g,ff,width);
        } else z=attention(name+"self_attn.",ctx,z,first);
        filter(1);
        for (size_t i=0;i<x.size();++i) x[i]+=z[i];
    }
    std::array<int,7> select(Rows x,int anchor) const {
        auto hidden=project("candidate_selector.hidden_projection",x,width,rank,false);
        using Choice=std::pair<float,int>;
        std::array<std::array<Choice,top>,7> best{};
        for (auto& row:best) row.fill({-INFINITY,0});
        Vec w(width);
        for (int i=0;i<vocab;++i) {
            float s=load<float>(scales_+i*4);
            auto row=logits_+i*width;
            for (int j=0;j<width;++j) w[j]=float(int8_t(row[j]))*s;
            for (int t=0;t<7;++t) {
                Choice c{dot(w.data(),x.data()+t*width,width),i};
                auto& b=best[t];
                auto less=[](auto a,auto b){return a.first>b.first;};
                if (c.first<=b.front().first) continue;
                std::pop_heap(b.begin(),b.end(),less);
                b.back()=c;
                std::push_heap(b.begin(),b.end(),less);
            }
        }
        // All seven full-vocabulary heads run together. Only the small
        // predecessor-conditioned shortlist depends on the previous pick.
        std::array<int,7> ids;
        for (int t=0;t<7;++t) {
            float winner=-INFINITY;
            int pick=-1;
            auto a=predecessor_+anchor*rank*2;
            for (auto [score,id]:best[t]) {
                auto b=successor_+id*rank*2;
                for (int j=0;j<rank;++j) score+=bf(a+2*j)*hidden[t*rank+j]*bf(b+2*j);
                if (score>winner) winner=score,pick=id;
            }
            if (pick<0) throw std::runtime_error("invalid DFlash scores");
            ids[t]=anchor=pick;
        }
        return ids;
    }

public:
    explicit DFlash(const stq::Container& file):
        model_(file,"dflash2"),embedding_(file,"gguf"),output_(file,"head_i8") {
        auto meta=nlohmann::json::parse(file.read("meta"));
        auto& spec=meta.at("dflash2");
        auto& lm=meta.at("head_i8");
        auto& emb=meta.at("tensors").at("token_embd.weight");
        if (spec.at("target_layers")!=std::array{19,23,27,31,35} ||
            spec.at("block")!=block || spec.at("window")!=2048 || !spec.at("causal").get<bool>() ||
            spec.at("layers")!=5 || spec.at("conv_group")!=group || spec.at("top_k")!=top ||
            spec.at("head_dim")!=head || spec.at("heads")!=16 || spec.at("kv_heads")!=2 ||
            lm.at("in")!=width || lm.at("out")!=vocab || emb.at("type")!="Q8_0" ||
            emb.at("shape")!=std::array{width,vocab})
            throw std::runtime_error("unsupported Qwen4 DFlash2 layout");
        mask_=spec.at("mask_token_id");
        eps_=spec.at("eps");
        theta_=spec.at("rope_theta");
        tensors_=std::move(spec.at("tensors"));
        embed_=embedding_.at(emb.at("offset").get<uint64_t>(),vocab*width/32*34);
        logits_=output_.at(0,vocab*width);
        scales_=output_.at(lm.at("scales_offset").get<uint64_t>(),vocab*4);
        predecessor_=tensor("candidate_selector.predecessor_codebook",{vocab,rank});
        successor_=tensor("candidate_selector.successor_codebook",{vocab,rank});
    }
    std::array<int,7> propose(Rows taps,int first,int anchor) const {
        if (taps.size()%(width*5) || taps.size()>2048*width*5 ||
            first<0 || first>INT32_MAX-2056 || unsigned(anchor)>=vocab || unsigned(mask_)>=vocab)
            throw std::invalid_argument("invalid DFlash feature window");
        auto ctx=project("fc",taps,width*5,width);
        norm("hidden_norm",ctx);
        Vec x(width*block);
        for (int t=0;t<block;++t)
            unpack(embed_+(t?mask_:anchor)*(width/32*34),x.data()+t*width,width,true);
        for (int i=0;i<5;++i) {
            auto name="layers."+std::to_string(i)+".";
            layer(name,ctx,x,first,false);
            layer(name,ctx,x,first,true);
        }
        norm("norm",x);
        return select(Rows(x).subspan(width),anchor);
    }
};
}
