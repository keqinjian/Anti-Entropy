#include "backends/cpu_attention_blocked.hpp"
#include "backends/cpu_attention_host.detail.hpp"

#include <array>
#include <functional>

namespace ae::cpu {
namespace {

std::size_t add(std::size_t a,std::size_t b) {
    if (a>std::numeric_limits<std::size_t>::max()-b)
        throw std::invalid_argument("blocked GQA extent overflow");
    return a+b;
}
std::size_t tile_size(GqaShape shape,GqaHostMode mode) {
    if (shape.dim!=256 || shape.kv_heads!=2 ||
        (shape.query_heads!=16 && shape.query_heads!=24))
        throw std::invalid_argument("unsupported blocked GQA geometry");
    if (mode==GqaHostMode::shared4) return 4;
    if (mode==GqaHostMode::shared8) return 8;
    throw std::invalid_argument("unsupported blocked GQA tile");
}

struct Cursor {
    GqaRow row{};
    std::size_t at=0,length=0;
    explicit Cursor(GqaRow r):row(r),length(gqa_visible_tokens(r)) {}
    Cursor()=default;
    std::size_t logical() const {
        if (at==length) return std::numeric_limits<std::size_t>::max();
        if (row.groups.empty()) return at;
        const auto grouped=row.groups.size()*gqa_group_tokens;
        if (at<grouped)
            return std::size_t(row.groups[at/gqa_group_tokens])*gqa_group_tokens+at%gqa_group_tokens;
        const auto context=row.position+1;
        return context-context%gqa_group_tokens+at-grouped;
    }
    std::size_t remaining() const {
        if (!row.groups.empty() && at<row.groups.size()*gqa_group_tokens)
            return gqa_group_tokens-at%gqa_group_tokens;
        return length-at;
    }
};

// Each segment is a contiguous logical group/tail, or a dense page when
// paging is active. Its two endpoints can split the pair's union. The
// run count is also bounded by the total number of visible logical tokens.
std::size_t segments(GqaRow row,bool paged) {
    const auto context=row.position+1;
    if (!row.groups.empty()) return add(row.groups.size(),context%gqa_group_tokens!=0);
    return paged ? context/gqa_page_tokens+(context%gqa_page_tokens!=0):1;
}
std::size_t run_bound(std::span<const GqaRow> rows,bool paged) {
    std::size_t bound=0;
    for (std::size_t r=0;r<rows.size();r+=2) {
        auto visible=gqa_visible_tokens(rows[r]), parts=segments(rows[r],paged);
        if (r+1<rows.size()) {
            visible=add(visible,gqa_visible_tokens(rows[r+1]));
            parts=add(parts,segments(rows[r+1],paged));
        }
        bound=std::max(bound,std::min(visible,detail::gqa_product(parts,2)));
    }
    return bound;
}
std::size_t worker_stride(std::size_t tile,std::size_t visible,std::size_t dim) {
    if (!visible) return 0;
    return detail::gqa_product(detail::gqa_product(tile,2),add(visible,dim));
}
std::size_t active_tasks(GqaShape shape,std::size_t tile) {
    const auto ratio=shape.query_heads/shape.kv_heads;
    return shape.kv_heads*(ratio/tile+(ratio%tile!=0));
}
GqaBlockLayout layout(GqaShape shape,std::span<const GqaRow> rows,bool paged,
                      std::size_t tile,unsigned workers,std::size_t visible) {
    if (!workers) throw std::invalid_argument("empty blocked GQA crew");
    return {run_bound(rows,paged),detail::gqa_product(std::min<std::size_t>(active_tasks(shape,tile),workers),
                                                     worker_stride(tile,visible,shape.dim))};
}

std::size_t join(std::span<GqaBlockRun> runs,GqaKv kv,std::size_t capacity,
                Cursor a,Cursor b,const std::stop_token& stop) {
    std::size_t n=0,steps=0;
    while (a.at<a.length || b.at<b.length) {
        detail::gqa_cancel(stop,steps++);
        const auto x=a.logical(),y=b.logical(),logical=std::min(x,y);
        unsigned mask=0;
        auto count=std::numeric_limits<std::size_t>::max();
        if (x==logical) {mask|=1;count=std::min(count,a.remaining());}
        else count=std::min(count,x-logical);
        if (y==logical) {mask|=2;count=std::min(count,b.remaining());}
        else count=std::min(count,y-logical);
        // Physical page identity can change at every boundary. A complete
        // four-token group (and an aligned tail) never straddles a page.
        if (!kv.pages.empty()) count=std::min(count,gqa_page_tokens-logical%gqa_page_tokens);
        const auto slot=detail::gqa_slot(logical,kv.pages,capacity);
        if (n && runs[n-1].mask==mask && runs[n-1].slot+runs[n-1].count==slot)
            runs[n-1].count+=count;
        else {
            if (n==runs.size()) throw std::logic_error("blocked GQA run bound");
            runs[n++]={slot,count,mask};
        }
        if (mask&1) a.at+=count;
        if (mask&2) b.at+=count;
    }
    return n;
}
using Bytes=std::span<const std::byte>;
bool overlap(Bytes a,Bytes b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const std::byte*> less;
    return less(a.data(),b.data()+b.size()) && less(b.data(),a.data()+a.size());
}
void disjoint(GqaKv kv,std::span<const GqaRow> rows,std::span<const float> q,
              std::span<float> out,GqaBlockScratch scratch) {
    const std::array writes{std::as_bytes(out),std::as_bytes(scratch.runs),std::as_bytes(scratch.workers)};
    const std::array reads{std::as_bytes(kv.keys),std::as_bytes(kv.values),std::as_bytes(kv.pages),
                           std::as_bytes(rows),std::as_bytes(q)};
    for (std::size_t i=0;i<writes.size();++i) {
        for (std::size_t j=0;j<i;++j)
            if (overlap(writes[i],writes[j])) throw std::invalid_argument("blocked GQA writable overlap");
        for (auto b:reads)
            if (overlap(writes[i],b)) throw std::invalid_argument("blocked GQA writable overlap");
        for (auto row:rows)
            if (overlap(writes[i],std::as_bytes(row.groups))) throw std::invalid_argument("blocked GQA writable overlap");
    }
}
} // namespace

bool gqa_blocked_available(GqaShape shape,GqaHostMode mode) {
    try { (void)tile_size(shape,mode); }
    catch (const std::invalid_argument&) { return false; }
    return gqa_host_available(shape,mode);
}
GqaBlockLayout gqa_blocked_scratch(GqaShape shape,std::span<const GqaRow> rows,
                                  bool paged,GqaHostMode mode,unsigned workers) {
    const auto tile=tile_size(shape,mode);
    std::size_t visible=0;
    for (auto row:rows) visible=std::max(visible,gqa_visible_tokens(row));
    return layout(shape,rows,paged,tile,workers,visible);
}
void gqa_attention_blocked(GqaShape shape,GqaKv kv,std::span<const GqaRow> rows,
                           std::span<const float> q_gate,std::span<float> out,
                           GqaBlockScratch scratch,Workers& workers,Crew crew,
                           GqaHostMode mode,std::stop_token stop) {
    detail::gqa_cancel(stop);
    const auto tile=tile_size(shape,mode);
    if (!gqa_blocked_available(shape,mode)) throw std::invalid_argument("blocked GQA AVX2/FMA unavailable");
    if (!crew.end) crew.end=workers.size();
    if (crew.begin>=crew.end || crew.end>workers.size())
        throw std::invalid_argument("invalid blocked GQA crew");
    const auto geometry=detail::gqa_validate(shape,kv,rows,q_gate,out,
        std::numeric_limits<std::size_t>::max(),[&](std::size_t t){detail::gqa_cancel(stop,t);});
    const auto need=layout(shape,rows,!kv.pages.empty(),tile,crew.end-crew.begin,geometry.visible);
    if (scratch.runs.size()<need.runs || scratch.workers.size()<need.worker_floats)
        throw std::invalid_argument("blocked GQA scratch is too small");
    disjoint(kv,rows,q_gate,out,scratch);
    const auto ratio=shape.query_heads/shape.kv_heads,per=ratio/tile+(ratio%tile!=0);
    const auto tasks=active_tasks(shape,tile),active=std::min<std::size_t>(tasks,crew.end-crew.begin);
    const auto stride=worker_stride(tile,geometry.visible,shape.dim);
    const auto scale=1.f/std::sqrt(float(shape.dim));
    for (std::size_t r=0;r<rows.size();r+=2) {
        detail::gqa_cancel(stop);
        const Cursor a(rows[r]),b=r+1<rows.size()?Cursor(rows[r+1]):Cursor();
        const auto n=join(scratch.runs,kv,geometry.capacity,a,b,stop);
        const auto runs=scratch.runs.first(n);
        const std::size_t lengths[]{a.length,b.length};
        const auto* q0=q_gate.data()+r*geometry.head_row*2;
        const auto* q1=b.length?q0+geometry.head_row*2:nullptr;
        auto* y0=out.data()+r*geometry.head_row;
        auto* y1=b.length?y0+geometry.head_row:nullptr;
        auto run=[&](unsigned id) {
            const auto lane=std::size_t(id-crew.begin);
            const auto each=tasks/active,rem=tasks%active;
            const auto lo=lane*each+std::min(lane,rem),hi=lo+each+(lane<rem);
            for (auto j=lo;j<hi;++j) {
                detail::gqa_cancel(stop);
                const auto offset=(j%per)*tile,first=(j/per)*ratio+offset;
                const auto heads=std::min(tile,ratio-offset);
                const auto q_offset=first*2*shape.dim,y_offset=first*shape.dim;
                const float* q[]{q0+q_offset,q1?q1+q_offset:nullptr};
                float* y[]{y0+y_offset,y1?y1+y_offset:nullptr};
                detail::gqa_blocked_avx2(shape,kv,runs,first,heads,q,y,lengths,
                    scratch.workers.subspan(lane*stride,stride),scale,stop);
            }
        };
        if (active==1) run(crew.begin);
        else workers.run(run,{crew.begin,crew.begin+unsigned(active)});
    }
    detail::gqa_cancel(stop);
}
} // namespace ae::cpu
