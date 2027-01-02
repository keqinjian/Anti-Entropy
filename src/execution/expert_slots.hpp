#pragma once

#include "codec/expert_pull.hpp"
#include "codec/expert_admission.hpp"
#include "codec/expert_demand.hpp"

#include "backends/qwen_ops.cuh"
#include "execution/qwen_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

namespace ae::qwen {

// A slot maps all three projections of one expert. Keep the LRU as a
// baseline and an eviction candidate for hot slots. Touch hits first so a
// miss early in the batch cannot evict an expert needed by a later row.
class ExpertSlots {
    struct Link { int key=-1,older,newer; };
    std::vector<Link> list_;
    std::vector<int> parked_;
    std::array<int,blocks*256> index_;
    const int begin_,depth_;
    int first_=0;
    bool sweeping_=false,incremental_=false;
    // Fraction of rows routed to each expert, smoothed across whole windows.
    // Decode owns uses_ between windows and must not age this history.
    std::vector<float> rates_;

    // Decay within each layer's observed rows. A sweep can skip the
    // final feed-forward layer on tiles that produce no logits.
    struct Use { uint64_t last=0; float frequency=0,bonus=-1e9f; };
    std::vector<Use> uses_;
    std::array<uint64_t,blocks> ticks_{};
    int cursor_=0;
    // A panel supplies a full route sample. With a 32-row half life,
    // 32 log2(frequency) - age ranks its decayed counts directly.
    const float history_;

    void observe(int layer,std::span<const cuda::Routes> rows,bool prompt=false) {
        if (uses_.empty()) return;
        auto& tick=ticks_[layer];
        auto* uses=uses_.data()+layer*256;
        // A long input provides a weak prior. Recent generated rows
        // should quickly outweigh a different task in the prompt.
        const float weight=(sweeping_ || prompt) ? 0.125f : 1.f;
        for (auto& row:rows) {
            ++tick;
            for (int id:row.ids) {
                auto& u=uses[id];
                u.frequency=weight+u.frequency*std::exp2(-float(tick-u.last)/32);
                u.bonus=history_*std::log2(u.frequency);
                u.last=tick;
            }
        }
    }
    float rank(int key) const {
        const auto& u=uses_[key];
        return u.bonus-float(ticks_[key/256]-u.last);
    }
    int victim(int layer) {
        if (uses_.empty() || sweeping_ || list_[first_].key<0) return first_;
        // Inspect one bounded slice per miss, plus the global LRU head.
        // The current layer may contain hits and earlier fills of this row.
        int cold=first_;
        float lowest=rank(list_[cold].key);
        for (int i=0;i<32;++i) {
            if (++cursor_==int(list_.size())) cursor_=0;
            const int key=list_[cursor_].key;
            if (key<0) return cursor_;
            if (key/256==layer) continue;
            const float value=rank(key);
            if (value<lowest) { lowest=value; cold=cursor_; }
        }
        return cold;
    }

    // Each layer runs once. Reuse empty slots and already consumed layers
    // before touching a future layer. Rank across depths without fixed quotas.
    void recycle(int layer,const std::array<int,256>& counts,int rows,int* missing,int n) {
        auto* rate=rates_.data()+layer*256;
        codec::update_density(rate,counts,rows);
        if (!n) return;

        // No layer is parked during a single-window sweep. Borrow the
        // reserved vector only until install() consumes these candidates.
        for (int i=0;i<int(list_.size());++i) {
            const int key=list_[i].key;
            if (key>=0 && key/256==layer && counts[key%256]) continue;
            parked_.push_back(i);
        }
        const int next=(layer+1)*256;
        auto colder=[&](int i,int j) {
            const int a=list_[i].key,b=list_[j].key;
            if (a<0 || b<0) return a==b ? i<j : a<b;
            if ((a<next)!=(b<next)) return a<next;
            return rates_[a]==rates_[b] ? rank(a)<rank(b) : rates_[a]<rates_[b];
        };
        auto first=parked_.begin();
        std::nth_element(first,first+n,parked_.end(),colder);
        // Pair increasing source and destination runs for mapped DMA.
        std::sort(first,first+n);
        std::sort(missing,missing+n);
    }

    void install(int layer,int* missing,int count,int* evicted=nullptr) {
        auto* directory=index_.data()+layer*256;
        for (int i=0;i<count;++i) {
            int slot=incremental_ ? parked_[i] : victim(layer);
            auto& key=list_[slot].key;
            if (evicted) evicted[missing[i]]=key;
            if (key>=0) index_[key]=-1;
            key=layer*256+missing[i];
            directory[missing[i]]=slot;
            touch(slot);
        }
        if (incremental_) parked_.clear();
        else std::sort(missing,missing+count,[=](int a,int b){ return directory[a]<directory[b]; });
    }

    void unlink(int i) {
        int left=list_[i].older,right=list_[i].newer;
        list_[left].newer=right;
        list_[right].older=left;
        if (i==first_) first_=right;
    }
    void append(int i) {
        int tail=list_[first_].older;
        list_[tail].newer=i;
        list_[first_].older=i;
        list_[i].older=tail;
        list_[i].newer=first_;
    }
    void touch(int i) { unlink(i); append(i); }

    void park_hot(int layer) {
        const int keep=int(parked_.size())/depth_;
        if (!keep) return;
        std::array<int,256> keys;
        int n=0;
        for (int key=layer*256;key<(layer+1)*256;++key)
            if (index_[key]>=0) keys[n++]=key;
        const int count=std::min(keep,n);
        std::partial_sort(keys.begin(),keys.begin()+count,keys.begin()+n,
                          [&](int a,int b){ return rank(a)>rank(b); });
        for (int i=0;i<count;++i) {
            int slot=index_[keys[i]];
            unlink(slot);
            parked_[(keep-1-i)*depth_+layer-begin_]=slot;
        }
    }
public:
    codec::ExpertDemand demand;
    explicit ExpertSlots(int n,int begin=0,bool elastic=false,unsigned preload=0,int end=blocks,bool panels=false)
        : list_(n),begin_(begin),depth_(end-begin),uses_(elastic ? blocks*256 : 0),history_(panels?32.f:8.f) {
        index_.fill(-1);
        parked_.reserve(n);
        for (int i=0;i<n;++i) list_[i]={-1,(i+n-1)%n,(i+1)%n};
        for (int i=0;i<int(preload)*256;++i) {
            list_[i].key=begin*256+i;
            index_[list_[i].key]=i;
            touch(i);
        }
    }

    // Ages are relative to the phase transition. The directory shares
    // neither a CPU pointer nor a model-sized copy of the weight bytes.
    void export_rows(codec::PullMap map,unsigned keep_begin=0,unsigned keep_end=0) const {
        for (int slot=0;slot<int(list_.size());++slot) map.keys[slot]=list_[slot].key;
        for (int k=begin_*256;k<(begin_+depth_)*256;++k) {
            const auto& u=uses_[k];
            int age=int(std::min<uint64_t>(ticks_[k/256]-u.last,1u<<24));
            if (!keep_end || unsigned(map.shadow[k])-keep_begin>=keep_end-keep_begin)
                map.shadow[k]=-1;
            map.entries[k]={index_[k],-age,u.frequency,u.bonus-float(age)};
        }
        map.state->rows=0;
        map.state->history=history_;
    }
    void import_rows(codec::PullMap map) {
        for (int slot=0;slot<int(list_.size());++slot) list_[slot].key=map.keys[slot];
        for (int k=begin_*256;k<(begin_+depth_)*256;++k) {
            const auto& e=map.entries[k];
            index_[k]=e.slot;
            if (e.last>0) uses_[k]={ticks_[k/256]+e.last,e.frequency,e.priority-float(e.last)};
        }
        for (auto& t:ticks_) t+=map.state->rows;
    }

    // Preserve last use within the window. Missing entries are sorted
    // separately by physical slot for contiguous transfers.
    int bind(int layer,std::span<const cuda::Routes> rows,int* map,int* missing,
             const std::array<bool,256>& bypass,int* evicted=nullptr,size_t payload=3*expert_bytes) {
        auto* directory=index_.data()+layer*256;
        std::array<int,256> counts{};
        int n=0;
        for (auto& row:rows) for (int id:row.ids) {
            if (unsigned(id)>=256) throw std::runtime_error("invalid expert id");
            if (++counts[id]>1 || bypass[id]) continue;
            if (directory[id]>=0) touch(directory[id]);
            else missing[n++]=id;
        }
        observe(layer,rows);
        if (rows.size()>=17) {
            for (int i=0;i<n;++i) demand.add(counts[missing[i]],payload);
            for (int i=0;i<256;++i) if (bypass[i]) {
                demand.add(counts[i],payload);
                counts[i]=0;
            }
        }
        if (incremental_) recycle(layer,counts,int(rows.size()),missing,n);
        install(layer,missing,n,evicted);
        for (auto& row:rows) for (int id:row.ids) if (!bypass[id]) touch(directory[id]);
        if (rows.size()==1) {
            for (int i=0;i<8;++i) {
                int id=rows[0].ids[i];
                map[i]=bypass[id]?-1:directory[id];
            }
        } else std::copy_n(directory,256,map);
        return n;
    }

    // Dense input uses almost every expert. The next full bank goes at
    // the LRU tail, behind the current one, without fabricating heat.
    int fill(int layer,int* map,int* missing) {
        enter(layer);
        auto* directory=index_.data()+layer*256;
        int n=0;
        for (int id=0;id<256;++id) {
            if (directory[id]>=0) touch(directory[id]);
            else missing[n++]=id;
        }
        install(layer,missing,n);
        std::copy_n(directory,256,map);
        return n;
    }

    void finish(int layer,std::span<const cuda::Routes> tail) {
        observe(layer,tail);
        leave(layer);
    }

    int slot(int layer,int e) const { return index_[layer*256+e]; }

    // Retire a Q6x4 panel into this layer's existing slots. No other
    // layer moves, even if its next transfer is already in flight.
    int retain(int layer,std::span<const cuda::Routes> tail,cuda::Q6Promotions& batch) {
        observe(layer,tail,true);
        const int start=layer*256;
        auto* dir=index_.data()+start;
        std::array<int,256> ids;
        int keep=0;
        for (int i=0;i<256;++i) {
            ids[i]=i;
            keep+=dir[i]>=0;
        }
        if (!keep || keep==256) return 0;
        std::nth_element(ids.begin(),ids.begin()+keep,ids.end(),[&](int a,int b) {
            const auto x=rank(start+a), y=rank(start+b);
            return x==y ? dir[a]>dir[b] : x>y;
        });
        int n=0,j=keep;
        for (int i=0;i<keep;++i) {
            const int id=ids[i];
            if (dir[id]>=0) continue;
            while (dir[ids[j]]<0) ++j;
            int& old=dir[ids[j++]];
            batch.moves[n++]={id,old};
            list_[old].key=start+id;
            dir[id]=old;
            old=-1;
        }
        return n;
    }

    // Seed empty physical slots with a consecutive prefix of a layer.
    // After a sweep the raw residents win over temporary duplicates.
    void seed(int first,int layer,int count) {
        for (int i=0;i<count;++i) {
            const int key=layer*256+i;
            if (index_[key]>=0) continue;
            list_[first+i].key=key;
            index_[key]=first+i;
        }
    }
    void discard_tail(int count) {
        for (int i=int(list_.size())-count;i<int(list_.size());++i) {
            int& key=list_[i].key;
            if (key>=0) index_[key]=-1;
            key=-1;
        }
    }

    // Protect recent experts of other layers while this layer streams.
    // Double buffering reserves two live layers. The physical tail of
    // each projection is lent to inter-window activations.
    void begin_sweep(int loan,bool overlap=false,bool single=false) {
        sweeping_=true;
        incremental_=single && !loan && !overlap && !uses_.empty();
        if (incremental_) {
            rates_.resize(uses_.size());
            return;
        }
        int available=int(list_.size())-loan;
        int keep=(available-(overlap?512:256))/depth_;
        parked_.assign(keep*depth_,-1);
        std::array<int,blocks> seen{};
        int slot=list_[first_].older;
        for (size_t i=0;i<list_.size();++i) {
            auto& entry=list_[slot];
            int older=entry.older;
            if (slot>=available) {
                unlink(slot);
                if (entry.key>=0) index_[entry.key]=-1;
                entry.key=-1;
            } else if (entry.key>=0 && uses_.empty()) {
                int layer=entry.key/256-begin_;
                if (seen[layer]<keep) {
                    unlink(slot);
                    parked_[(keep-1-seen[layer]++)*depth_+layer]=slot;
                }
            }
            slot=older;
        }
        if (!uses_.empty()) for (int layer=begin_;layer<begin_+depth_;++layer) park_hot(layer);
    }

    void enter(int layer) {
        if (layer<begin_) return;
        for (int i=layer-begin_;i<int(parked_.size());i+=depth_) {
            if (parked_[i]>=0) append(parked_[i]);
            parked_[i]=-1;
        }
    }
    void leave(int layer) {
        if (layer<begin_) return;
        if (!uses_.empty()) return park_hot(layer);
        for (int i=int(parked_.size())-depth_+layer-begin_;i>=0;i-=depth_) {
            int last=list_[first_].older;
            if (unsigned(list_[last].key-layer*256)>=256) break;
            unlink(last);
            parked_[i]=last;
        }
    }

    // Interleave by retention rank so that the first decode step can hit
    // at every depth. Empty slots go to the front of the eviction queue.
    void end_sweep(int loan) {
        sweeping_=incremental_=false;
        for (int slot:parked_) if (slot>=0) append(slot);
        parked_.clear();
        for (int i=int(list_.size())-loan;i<int(list_.size());++i) {
            append(i);
            first_=i;
        }
    }
};
}
