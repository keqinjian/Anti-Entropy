#include "backends/cpu_attention_host.detail.hpp"
#include "backends/cpu_features.hpp"

#include <array>
#include <functional>

namespace ae::cpu {
namespace {

std::size_t tile_size(GqaShape shape,GqaHostMode mode) {
    const auto [qh,kh,d]=shape;
    if (!qh || !kh || !d || qh%kh) throw std::invalid_argument("invalid GQA geometry");
    if (mode==GqaHostMode::scalar) return 1;
    if (d!=256 || kh!=2 || (qh!=16 && qh!=24))
        throw std::invalid_argument("unsupported shared GQA geometry");
    if (mode==GqaHostMode::shared4) return 4;
    if (mode==GqaHostMode::shared8) return 8;
    if (mode==GqaHostMode::shared12 && qh==24) return 12;
    throw std::invalid_argument("unsupported shared GQA tile");
}

std::size_t tiles_per_kv(GqaShape shape,std::size_t tile) {
    const auto heads=shape.query_heads/shape.kv_heads;
    return heads/tile+(heads%tile!=0);
}

std::size_t worker_floats(GqaShape shape,std::size_t tile,std::size_t visible) {
    if (!visible) return 0;
    if (tile==1) return visible;
    if (visible>std::numeric_limits<std::size_t>::max()-shape.dim)
        throw std::invalid_argument("GQA scratch extent overflow");
    return detail::gqa_product(tile,visible+shape.dim);
}

using Bytes=std::span<const std::byte>;
bool overlap(Bytes a,Bytes b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const std::byte*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}

void disjoint(GqaKv kv,std::span<const GqaRow> rows,std::span<const float> q,
              std::span<float> out,GqaHostScratch scratch) {
    const std::array writes{std::as_bytes(out),std::as_bytes(scratch.slots),std::as_bytes(scratch.workers)};
    const std::array reads{std::as_bytes(kv.keys),std::as_bytes(kv.values),std::as_bytes(kv.pages),
                           std::as_bytes(rows),std::as_bytes(q)};
    for (std::size_t i=0;i<writes.size();++i) {
        for (std::size_t j=0;j<i;++j)
            if (overlap(writes[i],writes[j])) throw std::invalid_argument("GQA writable overlap");
        for (auto b:reads)
            if (overlap(writes[i],b)) throw std::invalid_argument("GQA writable overlap");
        for (auto row:rows)
            if (overlap(writes[i],std::as_bytes(row.groups))) throw std::invalid_argument("GQA writable overlap");
    }
}
}

bool gqa_host_available(GqaShape shape,GqaHostMode mode) {
    try { (void)tile_size(shape,mode); }
    catch (const std::invalid_argument&) { return false; }
    static const bool simd=supports_avx2();
    return mode==GqaHostMode::scalar || simd;
}

std::size_t gqa_host_scratch_floats(GqaShape shape,GqaHostMode mode,
                                    std::size_t max_visible,unsigned workers) {
    const auto tile=tile_size(shape,mode);
    if (!workers) throw std::invalid_argument("empty GQA crew");
    const auto tasks=shape.kv_heads*tiles_per_kv(shape,tile);
    return detail::gqa_product(std::min<std::size_t>(tasks,workers),
                               worker_floats(shape,tile,max_visible));
}

void gqa_attention_host(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                        std::span<const float> q_gate,std::span<float> out,
                        GqaHostScratch scratch,Workers& workers,Crew crew,
                        GqaHostMode mode,std::stop_token stop) {
    detail::gqa_cancel(stop);
    const auto tile=tile_size(shape,mode);
    if (!gqa_host_available(shape,mode)) throw std::invalid_argument("GQA AVX2/FMA unavailable");
    if (!crew.end) crew.end=workers.size();
    if (crew.begin>=crew.end || crew.end>workers.size())
        throw std::invalid_argument("invalid GQA crew");
    const auto geometry=detail::gqa_validate(shape,kv,rows,q_gate,out,scratch.slots.size(),
                                              [&](std::size_t t){detail::gqa_cancel(stop,t);});
    const auto per_kv=tiles_per_kv(shape,tile),tasks=shape.kv_heads*per_kv;
    const auto active=std::min<std::size_t>(tasks,crew.end-crew.begin);
    const auto stride=worker_floats(shape,tile,geometry.visible);
    if (scratch.slots.size()<geometry.visible ||
        scratch.workers.size()<detail::gqa_product(active,stride))
        throw std::invalid_argument("host GQA scratch is too small");
    disjoint(kv,rows,q_gate,out,scratch);
    detail::gqa_cancel(stop);
    const auto ratio=shape.query_heads/shape.kv_heads;
    const auto dim=shape.dim;
    const auto scale=1.f/std::sqrt(float(dim));
    for (std::size_t r=0;r<rows.size();++r) {
        detail::gqa_cancel(stop);
        std::size_t length=0;
        detail::gqa_tokens(rows[r],[&](std::size_t t) {
            detail::gqa_cancel(stop,length);
            scratch.slots[length++]=detail::gqa_slot(t,kv.pages,geometry.capacity);
        });
        const std::span<const std::size_t> slots=scratch.slots.first(length);
        const auto* q=q_gate.data()+r*geometry.head_row*2;
        auto* dst=out.data()+r*geometry.head_row;
        auto run=[&](unsigned id) {
            const auto lane=std::size_t(id-crew.begin);
            const auto each=tasks/active,rem=tasks%active;
            const auto lo=lane*each+std::min(lane,rem),hi=lo+each+(lane<rem);
            const auto temp=scratch.workers.subspan(lane*stride,stride);
            for (auto j=lo;j<hi;++j) {
                detail::gqa_cancel(stop);
                const auto offset=(j%per_kv)*tile;
                const auto first=(j/per_kv)*ratio+offset;
                const auto heads=std::min(tile,ratio-offset);
                const auto* query=q+first*2*dim;
                auto* output=dst+first*dim;
                if (mode==GqaHostMode::scalar)
                    detail::gqa_head_scalar(shape,kv,slots,first,query,output,temp,scale,
                        [&](std::size_t t){detail::gqa_cancel(stop,t);});
                else detail::gqa_shared_avx2(shape,kv,slots,first,heads,query,output,temp,scale,stop);
            }
        };
        if (active==1) run(crew.begin);
        else workers.run(run,{crew.begin,crew.begin+unsigned(active)});
    }
    detail::gqa_cancel(stop);
}

} // namespace ae::cpu
