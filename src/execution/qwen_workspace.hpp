#pragma once

#include "backends/qwen_ops.cuh"
#include "backends/workspace.hpp"
#include "backends/gdn.cuh"
#include "backends/distribution.cuh"
#include "backends/qsa.cuh"
#include <numeric>
#include <span>
#include <algorithm>
#include "codec/ple.hpp"
#include "codec/kv.hpp"
#include "codec/expert_pull.hpp"
#include "execution/qwen_weights.hpp"

namespace ae::qwen {

// A prefill view and its small-row graph view share one slab. Logits, token
// IDs and positions keep their addresses across the change of owner.
struct Workspace {
    static constexpr int mixer_rows=mixer_panel_rows;
    float *residual,*normal,*low,*gate,*x,*ple,*q,*k,*v,*attn,*y;
    float *gdn,*pair;
    float *scores,*shared_score,*hidden,*up,*routed,*shared,*logits;
    int *position,*tokens,*offsets,*order,*slots;
    cuda::Routes* top;
    Tile* tiles;
    size_t bytes=0;
    int gdn_rows;
    size_t gdn_bytes;

    explicit Workspace(size_t n,std::byte* storage=nullptr,size_t outputs=1,bool draft=false,int sm=0,
                       size_t controls=0)
        : gdn_rows(int(cuda::gdn_scratch_rows(n,sm))) {
        WorkspaceCursor take{storage,bytes};
        take(logits,vocab*outputs);
        take(position,std::max(n,controls));
        take(tokens,std::max(n,controls));
        take(residual,n*8192);
        take(low,n*260);
        take(x,n*2048);
        take(scores,n*256);
        take(shared_score,n);
        // The parallel shared FFN reuses K and V. Both must coexist with
        // routed expert outputs, so they stay outside the phase-local arena.
        take(k,n*512);
        take(v,n*512);
        take(offsets,257);
        take(order,8*n);
        take(slots,256);
        take(top,n);
        take(tiles,n);

        // Same stream, disjoint lifetimes. Residuals and all persistent
        // state live outside these views, including the rejection tape.
        auto phase=take.phases();
        phase([&](auto alloc) {
            const auto rows=std::min<size_t>(n,mixer_rows);
            alloc(normal,rows*8192);
            alloc(gate,rows*8192);
            alloc(pair,draft?n*16384:0);
        });
        phase([&](auto alloc) {
            alloc(q,n*12288);
            alloc(attn,n*4096);
            // PLE finishes before recurrence. Output projection follows it.
            const auto scratch=size_t(gdn_rows)*cuda::gdn_prefill_floats;
            // The FFN already holds 22528 floats per row in this same phase arena.
            // During attention the preceding mixer is done and y is not yet live.
            const auto floats=std::max(n*6144,scratch);
            gdn_bytes=floats*sizeof(float);
            alloc(gdn,floats);
            ple=gdn;
            y=gdn?gdn+n*2048:nullptr;
        });
        phase([&](auto alloc) {
            alloc(hidden,n*4096);
            alloc(shared,n*2048);
            alloc(routed,std::max(n*8*2048,cuda::draw_bytes/sizeof(float)));
            up=routed; // SwiGLU has consumed Up before Down writes its first row.
        });
    }

    static Workspace decode_view(size_t window,std::byte* storage,size_t outputs,int sm) {
        return Workspace(codec::PullMap::max_rows,storage,outputs,false,sm,window);
    }

    // y starts at 18432 floats per capacity row, beyond the two 8192-wide
    // mixer buffers. Short verification can inject it directly during RMS.
    const float* deferred_projection(const Mixer& ffn,int n) const {
        const bool packed=n>=2 && n<=4 && (ffn.verify_mask & (1u<<n));
        return packed || n>=2*mixer_rows ? y : nullptr;
    }
};

// Both the target and MTP use the same four-way connection and shared FFN.
// The final head omits the four injection weights carried by internal layers.
inline void mixer(const Mixer& layer,Workspace& w,cudaStream_t s,int n=1,int first=0,
                  const float* update=nullptr,bool expose=false) {
    const auto& down=layer.down;
    const auto& up=layer.up;
    const bool q8=down.format==cuda::Encoding::Q8_0 && up.format==cuda::Encoding::Q8_0;
    const bool pack_norm=n==8 || ((n>=2 && n<=4) && down.rows==260 && !expose);
    if (q8 && pack_norm) {
        const auto* panel=(layer.verify_mask & (1u<<n)) ? layer.verify_panel : nullptr;
        auto* residual=w.residual+8192*first;
        if (update) cuda::inject_norm4_packed(residual,update,w.low,layer.norm,w.normal,s,n,
                                              panel,cuda::hc_verify_down_bytes);
        else cuda::norm4_packed(residual,layer.norm,w.normal,s,n,panel,cuda::hc_verify_down_bytes);
        cuda::mix_q8_packed(down.data,up.data,w.normal,w.low,w.x,down.rows,s,n,layer.hc_candidate,panel,w.gate);
        return;
    }
    constexpr int panel=Workspace::mixer_rows;
    // Complete mixer tiles use only BLAS workspace, leaving the expansion slab
    // free for both weights. The tail may overwrite it after the last full tile.
    const bool half=n>=panel && !expose && down.rows==260 && up.dense && up.dense==down.dense &&
        up.dense->half_mix();
    const auto* d=half ? down.half_view(panel) : nullptr;
    const auto* u=d ? up.half_view(panel,down.cols*down.rows) : nullptr;
    // A retained, unsplit up projection never touches the shared Dense slab.
    // Keep the down projection's five padded weight slices there across panels.
    const auto* retained=!u && n>=panel && q8 && down.rows==260 && up.expanded && up.dense && up.dense==down.dense
        ? up.dense->unsplit_columns(up.format,up.data,up.cols,up.rows,panel,up.expanded) : nullptr;
    // The mixer works independently on each row. Keep its wide activations
    // local while letting routing and attention see the full prefill tile.
    for (int j=0;j<n;j+=panel) {
        const int rows=std::min(n-j,panel);
        auto* low=w.low+j*down.rows;
        auto* x=w.x+j*width;
        auto* residual=w.residual+8192*(first+j);
        const auto* y=update ? update+j*width : nullptr;
        if (u && rows==panel) {
            // Store four FP32 scales per token after the half-width input.
            auto* scales=w.normal+rows*4096;
            cuda::norm4_half(residual,y,low,layer.norm,w.normal,scales,s,rows);
            down.dense->multiply_half(d,w.normal,low,down.cols,down.rows,rows);
            cuda::mix_half(u,low,residual,layer.norm,scales,x,w.scores,s,rows);
            continue;
        }
        if (y) cuda::inject_norm4(residual,y,low,layer.norm,w.normal,s,rows);
        else cuda::norm4(residual,layer.norm,w.normal,s,rows);
        if (rows<=cuda::mix_q8_rows && q8) {
            cuda::mix_q8(down.data,up.data,w.normal,low,x,down.rows,s,rows);
            continue;
        }
        if (retained && rows==panel && down.dense->mix_down_q8(j ? nullptr : down.data,w.normal,low,w.scores)) {
            cuda::mix_columns(retained,w.scores,w.normal,x,s,rows);
            continue;
        }
        down(w.normal,low,s,rows);
        float* packed=rows==1?nullptr:w.scores;
        cuda::activate_hc(low,s,rows,packed,down.rows);
        if (rows>=256 && up.dense) {
            if (auto* columns=up.dense->unsplit_columns(up.format,up.data,up.cols,up.rows,rows,
                                                        up.expanded,up.short_fp32)) {
                cuda::mix_columns(columns,packed,w.normal,x,s,rows);
                continue;
            }
        }
        up(packed?packed:low,w.gate,s,rows);
        cuda::mix(w.normal,w.gate,x,s,rows);
    }
}

inline bool join_router_scores(const Layer& layer,int n) {
    return (n>=2 && n<=4) && layer.router.format==cuda::Encoding::F32;
}

inline void shared_expert(const Layer& layer,Workspace& w,cudaStream_t s,int n=1,bool joined=false) {
    const auto& m=layer.shared;
    // The shared gate is only consumed by the merge, after both streams join.
    if (!joined) layer.shared_router(w.x,w.shared_score,s,n);
    const bool q8=m[0].format==cuda::Encoding::Q8_0 && m[1].format==cuda::Encoding::Q8_0;
    if (n<=4 && q8) {
        cuda::gate_up_q8(m[0].data,m[1].data,w.x,w.hidden,s,n);
    } else if (n!=4096 || !q8 || !m[0].dense ||
               !m[0].dense->gate_up_q8(m[0].data,m[1].data,w.x,w.hidden,m[0].cols,m[0].rows,n)) {
        m[0](w.x,w.hidden,s,n);
        m[1](w.x,w.up,s,n);
        cuda::swiglu(w.hidden,w.up,n*512,s);
    }
    m[2](w.hidden,w.shared,s,n);
}

struct Recurrence {
    float history[history_count], state[state_count];
};

struct KvView {
    float* keys=nullptr;
    float* values=nullptr;
    const int* pages=nullptr;
};

// Copy completed attention rows without sharing physical pages. Merge adjacent
// page runs and move every K/V bank of the stage with one pitched copy.
struct PrefixCopy {
    std::span<const int> src,dst;
    unsigned first,last;

    // Empty maps denote contiguous KV, including a borrowed prefill stage.
    void runs(auto&& copy) const {
        constexpr auto page=cuda::qsa_page_tokens;
        auto contiguous=[](auto map,unsigned p) { return map.empty() || map[p]==map[p-1]+1; };
        for (unsigned i=first;i<last;) {
            const auto p=i/page;
            auto end=last;
            const size_t a=src.empty()?i:size_t(src[p])*page+i%page;
            const size_t b=dst.empty()?i:size_t(dst[p])*page+i%page;
            if (!src.empty() || !dst.empty()) {
                for (unsigned next=p+1;next*page<last;++next) {
                    if (contiguous(src,next) && contiguous(dst,next)) continue;
                    end=next*page;
                    break;
                }
            }
            copy(a,b,end-i);
            i=end;
        }
    }
    void kv(float* to,const float* from,size_t pitch,int banks,cudaStream_t s) const {
        if (!banks) return;
        runs([&](size_t a,size_t b,size_t count) {
            const auto stride=pitch*512*sizeof(float);
            cuda::check(cudaMemcpy2DAsync(to+b*512,stride,from+a*512,stride,
                        count*512*sizeof(float),banks,cudaMemcpyDeviceToDevice,s));
        });
    }
    void pools(float* to,const float* from,size_t groups,int layers,cudaStream_t s) const {
        if (!layers || !to || first/4==last/4) return;
        const size_t offset=first/4*cuda::qsa_pool_width;
        const auto pitch=groups*cuda::qsa_pool_width*sizeof(float);
        cuda::check(cudaMemcpy2DAsync(to+offset,pitch,from+offset,pitch,
                    (last/4-first/4)*cuda::qsa_pool_width*sizeof(float),layers,cudaMemcpyDeviceToDevice,s));
    }
};

// A segment stores its FP32 prefix, then FP16 layers, then an INT8 suffix.
// Counts exclude the independent FP32 draft cache.
struct KvPacking {
    unsigned half=0,i8=0;
    bool prefix=false;

    constexpr KvStorage storage(unsigned layers,size_t layer) const {
        if (i8 && layer>=layers-i8) return prefix ? KvStorage::prefix8 : KvStorage::i8;
        if (half && layer>=layers-i8-half) return KvStorage::f16;
        return KvStorage::f32;
    }

    constexpr size_t words_before(unsigned layers,size_t layer) const {
        const auto full=std::min<size_t>(layer,layers-half-i8);
        const auto middle=std::min<size_t>(layer-full,half);
        return full*kv_words(KvStorage::f32)+middle*kv_words(KvStorage::f16)+
               (layer-full-middle)*kv_words(KvStorage::i8);
    }
};

// K/V pages belong to a segment. The page map is shared across its attention
// layers. Index groups use logical positions and survive physical remapping.
struct Context {
    float *ple,*keys,*pools,*tail,*index_q,*index_k,*scores,*partials;
    Recurrence* gdn;
    int *selected,*pages;
    size_t bytes=0,recurrent_bytes=0,scratch_bytes=0;
    int capacity,pool_count;
    size_t physical;
    KvPacking packing;
    Segment segment;
    cuda::RotaryGrid grid;
    static int delta_count(int end) { return end-end/4; }

    static constexpr unsigned page_capacity(unsigned context) {
        constexpr unsigned page=cuda::qsa_page_tokens;
        return (context+page-1)/page*page;
    }
    static unsigned physical_capacity(const Request& req) {
        return req.kv_pool_tokens ? req.kv_pool_tokens : page_capacity(req.context);
    }

    static size_t shared_bytes(const Request& r,Segment seg) {
        return size_t(seg.end/4-seg.begin/4+int(seg.drafts(r)))*2*r.kv_pool_tokens*512*sizeof(float);
    }

    // Page IDs and positions count tokens. Physical bank offsets count float-sized words.
    unsigned kv_layers() const { return segment.end/4-segment.begin/4; }
    unsigned kv_pitch(size_t layer=0) const { return kv_words(packing.storage(kv_layers(),layer)); }
    size_t kv_bank_words(size_t layer=0) const { return kv_extent(packing.storage(kv_layers(),layer),physical); }
    size_t kv_offset(size_t layer) const {
        const auto words=physical*packing.words_before(kv_layers(),layer);
        const auto start=kv_layers()-packing.i8;
        if (!packing.prefix || layer<=start) return 2*words;
        const auto extra=kv_extent(KvStorage::prefix8,physical)-kv_extent(KvStorage::i8,physical);
        return 2*(words+(layer-start)*extra);
    }

    Context(const Request& req,Segment seg,KvPacking layout={},
            std::byte* storage=nullptr,float* shared=nullptr,std::byte* scratch=nullptr)
        : capacity(page_capacity(req.context)),pool_count(capacity/4),
          physical(physical_capacity(req)),
          packing(layout),segment(seg) {
        WorkspaceCursor take{storage,bytes};
        const size_t layers=seg.end/4-seg.begin/4;
        const bool long_context=req.context>cuda::qsa_dense_limit && layers;
        const size_t idx=long_context?layers:0;
        const size_t n=long_context?req.window:0;
        take(ple,seg.owns(1)?ple_history_count:0);
        take(gdn,delta_count(seg.end)-delta_count(seg.begin));
        take(tail,idx*3*128);
        recurrent_bytes=bytes;
        if (req.kv_pool_tokens) keys=shared;
        else take(keys,kv_offset(layers));
        take(pools,idx*pool_count*128);
        take(pages,long_context?capacity/64:0);
        // Sequential prefill spans reuse one whole scratch area. Concurrent
        // decode rows take distinct slices from it in attention_lane().
        WorkspaceCursor temp{scratch,scratch_bytes};
        temp(index_q,n*512);
        temp(index_k,n*128);
        temp(scores,std::min<size_t>(n,cuda::qsa_score_rows)*pool_count);
        temp(selected,n*cuda::qsa_selected);
        const int split=req.batch_verify && req.parallel>1 ? cuda::qsa_lane_rows : cuda::qsa_split_rows;
        temp(partials,!req.serial_attention && layers ?
             std::min<int>(req.window,split)*cuda::qsa_partial_floats:0);
    }

    void initialize(cudaStream_t stream) {
        if (pages) {
            std::vector<int> physical(capacity/64);
            std::iota(physical.begin(),physical.end(),0);
            // Initialize the page table on its consumer stream before
            // releasing the temporary host storage or capturing a graph.
            cuda::check(cudaMemcpyAsync(pages,physical.data(),physical.size()*sizeof(int),cudaMemcpyHostToDevice,stream));
            cuda::check(cudaStreamSynchronize(stream));
        }
        reset(stream);
    }
    void reset(cudaStream_t stream) {
        if (ple) cuda::check(cudaMemsetAsync(ple,0,ple_history_count*sizeof(float),stream));
        if (gdn) cuda::check(cudaMemsetAsync(gdn,0,(delta_count(segment.end)-delta_count(segment.begin))*sizeof(Recurrence),stream));
        if (tail) cuda::check(cudaMemsetAsync(tail,0,(segment.end/4-segment.begin/4)*3*128*sizeof(float),stream));
    }

    KvView kv(size_t layer) const {
        auto* k=keys+kv_offset(layer);
        return {k,k+kv_bank_words(layer),pages};
    }

    void copy_recurrence(Context& dst,auto&& copy) const {
        if (ple) copy(dst.ple,ple,ple_history_count);
        const int first=delta_count(segment.begin);
        if (gdn) copy(dst.gdn+(first-delta_count(dst.segment.begin)),gdn,delta_count(segment.end)-first);
        if (pages) {
            constexpr size_t width=3*cuda::qsa_pool_width;
            const int base=segment.begin/4-dst.segment.begin/4;
            copy(dst.tail+base*width,tail,(segment.end/4-segment.begin/4)*width);
        }
    }

    // A fork boundary needs the complete recurrence but only the new KV
    // and completed index groups since the previous handoff.
    void copy_prefix(Context& dst,const PrefixCopy& range,auto&& copy) const {
        copy_recurrence(dst,copy);

        // A helper stores only its local QSA layers. The destination can
        // also have a different physical KV stride and logical pool pitch.
        constexpr size_t key=cuda::qsa_pool_width;
        const int base=segment.begin/4-dst.segment.begin/4;
        const int layers=segment.end/4-segment.begin/4;
        const size_t group=range.first/4,groups=range.last/4-group;
        for (int i=0;i<layers;++i) {
            const auto from=kv(i), to=dst.kv(base+i);
            range.runs([&](size_t a,size_t b,size_t count) {
                const auto storage=packing.storage(kv_layers(),i);
                const auto src=kv_extent(storage,a), dest=kv_extent(storage,b);
                const auto words=kv_extent(storage,a+count)-src;
                copy(to.keys+dest,from.keys+src,words);
                copy(to.values+dest,from.values+src,words);
            });
            if (pages && groups)
                copy(dst.pools+((base+i)*dst.pool_count+group)*key,pools+(i*pool_count+group)*key,groups*key);
        }
    }

    cuda::QsaLane attention_lane(const Qsa& a,int i,const int* cursor,int row=0,float* raw=nullptr) const {
        const size_t layer=i/4-segment.begin/4;
        auto view=kv(layer);
        cuda::QsaIndex index{};
        if (pages) {
            index={index_q+row*512,raw?raw:index_k+row*128,a.inq,a.ink,
                   pools+layer*pool_count*128,tail+layer*3*128,
                   scores+row*pool_count,selected+row*cuda::qsa_selected,capacity,pages};
        }
        if (partials) index.partials=partials+row*cuda::qsa_partial_floats;
        index.grid=grid;
        return {view.keys,view.values,0,index,cursor,packing.storage(kv_layers(),layer)};
    }

    unsigned attend(const Qsa& a,int i,Workspace& w,int start,int n,cudaStream_t s,
                    float* raw=nullptr,bool projected=false,bool tile=false,bool fast=false) {
        auto* cursor=(n==1 || start<0)?w.position:nullptr;
        auto* ik=raw?raw:index_k;
        auto lane=attention_lane(a,i,cursor,0,ik);
        auto* k=lane.keys;
        auto* v=lane.values;
        if (pages) {
            if (!projected) {
                a.iq(w.x,index_q,s,n);
                a.ik(w.x,ik,s,n);
            }
            lane.position=start;
            return cuda::qsa_indexed(w.q,w.k,w.v,a.nq,a.nk,w.attn,lane,n,s,
                                     {w.gdn,w.gdn_bytes,tile,fast});
        } else if (n==1) {
            cuda::qsa(w.q,w.k,w.v,a.nq,a.nk,k,v,w.attn,w.position,s,partials,grid);
        } else {
            cuda::qsa_batch(w.q,w.k,w.v,a.nq,a.nk,k,v,w.attn,start,n,s,partials,cursor,grid);
        }
        return 0;
    }
};
}
