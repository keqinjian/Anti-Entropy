#pragma once
#include "execution/expert_slots.hpp"
#include "execution/sweep_space.hpp"
#include <utility>

namespace ae::qwen {

// Decode can keep compressed victims in the unused end of each KV plane.
// Both prefill layouts may recover those bytes before requesting host DMA.
class ExpertLoans {
    const Weights& weights_;
    ExpertSlots& slots_;
    cudaStream_t copy_;
    const int pitch_,tags_;
    const codec::PullMap mirror_;
    const unsigned work_;
    struct DecodeTail {
        const std::byte* keys;
        size_t plane_bytes,tile_bytes;
        unsigned planes,parked,limit;
    } prior_{};

public:
    ExpertLoans(const Layout& plan,const Weights& w,ExpertSlots& slots,cudaStream_t copy,
                codec::PullMap mirror,int capacity)
        : weights_(w),slots_(slots),copy_(copy),pitch_(plan.slots),
          tags_(capacity+plan.down_slots),mirror_(mirror),work_(plan.work_slots) {}

    void reset() { prior_.keys=nullptr; }

    const std::byte* source(int layer,int id) const {
        if (!prior_.keys) return nullptr;
        const int key=layer*256+id;
        const unsigned x=mirror_.shadow[key];
        if (x<work_ || x>=prior_.limit || mirror_.keys[tags_+x]!=key) return nullptr;

        // Match codec::loan_address. Residual tiles occupy the high end
        // of each plane and may overlap part of the next expert.
        const unsigned loan=x-work_,plane=loan%prior_.planes;
        const unsigned parked=prior_.parked/prior_.planes+unsigned(plane<prior_.parked%prior_.planes);
        const size_t distance=(loan/prior_.planes)*3*expert_bytes;
        if (distance<parked*prior_.tile_bytes) return nullptr;
        return prior_.keys+(plane+1)*prior_.plane_bytes-distance-3*expert_bytes;
    }

    bool restore(int layer,int id,int slot) const {
        const auto* src=source(layer,id);
        if (!src) return false;
        for (int p=0;p<3;++p) {
            auto* dst=weights_.expert_bank.data()+(size_t(p)*pitch_+slot)*expert_bytes;
            cuda::check(cudaMemcpyAsync(dst,src+p*expert_bytes,expert_bytes,cudaMemcpyDeviceToDevice,copy_));
        }
        return true;
    }

    // Consume the returned decode directory once. Scratch is already in use
    // again. Only KV slots outside both the old and the new prefix survive.
    void resume(const SweepSpace& space,float* keys,unsigned end,unsigned parked=0,size_t stride=0) {
        prior_.keys=nullptr;
        const unsigned old=std::exchange(mirror_.state->limit,0);
        if (!space.capacity || old<=work_) return;
        const unsigned limit=std::min(old,space.lend(end,work_));
        if (limit<=work_) return;
        prior_={reinterpret_cast<const std::byte*>(keys),space.bytes(),
                stride,space.planes,parked,limit};
    }

    // Keep the slot order chosen by bind(). Only the misses still need host DMA.
    int reclaim(int layer,std::span<int> ids) {
        if (!prior_.keys) return int(ids.size());
        int cold=0;
        for (int id:ids) if (!restore(layer,id,slots_.slot(layer,id))) ids[cold++]=id;
        mirror_.state->counters.swaps+=ids.size()-cold;
        return cold;
    }
};

// Up to two short-lived Q6x4 panels at the end of each projection. The rest
// stays in native order so a tool turn can reuse the decode working set.
// With both panels the DMA stream can also prepare the next layer.
class ExpertPanels {
    static constexpr size_t span=256*expert_bytes;
    static constexpr int tiles=int(expert_bytes/(32*210));
    const Weights& weights_;
    ExpertSlots& slots_;
    cudaStream_t copy_;
    cuda::Event free_,sample_;
    cuda::Routes* tail_;
    int taken_=0;
    const int first_,end_,pitch_;
    int base_=0,panels_=0;
    bool active_=false;
    ExpertLoans& loans_;
    struct View {
        std::array<Matrix,3> proj;
        cuda::Event ready;
        int layer=-1;
        bool pending=false;
        void wait(cudaStream_t main) {
            if (pending) ready.after(main);
            pending=false;
        }
    };
    std::array<View,2> views_;

    std::byte* bank(int p) const { return weights_.expert_bank.data()+p*pitch_*expert_bytes; }
    int offset(int layer) const { return base_+(layer%panels_)*256; }

    void issue(int layer) {
        auto& v=views_[layer%panels_];
        const int panel=offset(layer);
        const auto& source=weights_.layers[layer].experts;
        cuda::Q6PanelSlots map;
        int misses=0;
        for (int i=0;i<256;++i) {
            map.index[i]=slots_.slot(layer,i);
            if (map.index[i]>=0) continue;
            if (loans_.restore(layer,i,panel+i))
                map.index[i]=-2; // Already staged. Gather packs all negative slots in place.
            else ++misses;
        }
        // A mapped PCIe read ties up SMs needed by the preceding layer.
        // Queue contiguous gaps on the copy engine first, then interleave
        // them with resident experts from arbitrary physical slots.
        if (misses && misses<256) {
            for (int i=0;i<256;) {
                if (map.index[i]!=-1) { ++i; continue; }
                const int first=i;
                while (i<256 && map.index[i]==-1) ++i;
                for (int p=0;p<3;++p) {
                    auto* dst=bank(p)+(panel+first)*expert_bytes;
                    auto* src=source[p].data+first*expert_bytes;
                    cuda::check(cudaMemcpyAsync(dst,src,(i-first)*expert_bytes,cudaMemcpyHostToDevice,copy_));
                }
            }
        }
        for (int p=0;p<3;++p) {
            auto* dst=bank(p)+panel*expert_bytes;
            const auto& m=source[p];
            if (misses==256) {
                cuda::check(cudaMemcpyAsync(dst,m.data,span,cudaMemcpyHostToDevice,copy_));
                cuda::pack_q6_tiles(dst,256*tiles,m.cols,copy_);
            } else cuda::gather_q6_tiles(dst,bank(p),map,tiles,m.cols,copy_);
            v.proj[p]=m;
            v.proj[p].data=dst;
            v.proj[p].format=cuda::Encoding::Q6x4;
        }
        v.ready.record(copy_);
        v.pending=true;
        v.layer=layer;
        uploaded+=3*misses*expert_bytes;
        traffic.bytes+=3*span;
        traffic.reuse+=3*(256-misses)*expert_bytes;
    }
public:
    uint64_t uploaded=0;
    Completion::PanelTraffic traffic;
    ExpertPanels(const Layout& plan,const Weights& w,ExpertSlots& slots,cudaStream_t copy,
                 cuda::Routes* tail,ExpertLoans& loans)
        : weights_(w),slots_(slots),copy_(copy),tail_(tail),first_(plan.resident),end_(plan.segment.end),
          pitch_(plan.slots),loans_(loans) {
        const int count=plan.seed_per_layer();
        for (int i=first_;i<plan.seed_end();++i) slots_.seed((i-first_)*count,i,count);
    }

    bool active() const { return active_; }
    const std::array<Matrix,3>* panel(int layer,cudaStream_t main) {
        if (!active_ || layer<first_) return nullptr;
        auto& v=views_[layer%panels_];
        v.wait(main);
        return &v.proj;
    }

    bool begin(int rows,int loan,cudaStream_t main) {
        release(main);
        panels_=std::min(2,(pitch_-loan)/256);
        if (panels_!=2) loans_.reset();
        if (!panels_ || rows<2048) return false;
        active_=true;
        base_=pitch_-loan-256*panels_;
        slots_.discard_tail(pitch_-base_);
        free_.record(main);
        free_.after(copy_);
        issue(first_);
        return true;
    }
    void enter(int layer,cudaStream_t main) {
        if (layer<first_) return;
        if (layer>first_) {
            free_.record(main);
            free_.after(copy_);
        }
        // Rendezvous with the copy stream only at the first consumer.
        if (panels_==1) {
            if (layer!=first_) issue(layer);
        } else if (layer+1<end_) issue(layer+1);
    }
    // Capture while the shared and routed products are still queued.
    // The staging buffer is idle throughout a sweep of packed panels.
    void sample(const cuda::Routes* routes,int rows,cudaStream_t main) {
        taken_=std::min(rows,128);
        cuda::check(cudaMemcpyAsync(tail_,routes+rows-taken_,taken_*sizeof(*tail_),cudaMemcpyDeviceToHost,main));
        sample_.record(main);
    }
    void retire(int layer,cudaStream_t main) {
        if (!taken_) return;
        sample_.wait();
        cuda::Q6Promotions batch{};
        const int count=slots_.retain(layer,{tail_,size_t(taken_)},batch);
        taken_=0;
        if (!count) return;
        traffic.promoted+=3*count*expert_bytes;
        auto& projections=views_[layer%panels_].proj;
        for (int p=0;p<3;++p)
            cuda::promote_q6_tiles(bank(p),projections[p].data,batch,count,tiles,projections[p].cols,main);
    }
    void finish() { active_=false; uploaded=0; }
    void cancel(cudaStream_t main) { for (auto& v:views_) v.wait(main); }

    // Restore just the borrowed panels, including after a cancelled sweep.
    // The graph will own every slot again before its first routed token.
    void release(cudaStream_t stream) {
        for (auto& v:views_) if (v.layer>=0) {
            v.wait(stream);
            int slot=offset(v.layer);
            for (int p=0;p<3;++p)
                cuda::unpack_q6_tiles(bank(p)+slot*expert_bytes,256*tiles,v.proj[p].cols,stream);
            slots_.seed(slot,v.layer,256);
            v.layer=-1;
        }
    }
};
}
