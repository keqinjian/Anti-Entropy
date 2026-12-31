#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ae::draft {

// Immutable once published. Only the last 4096 visible tokens are eligible.
// One bounded table per retained answer. Hashes choose candidates, never IDs.
class ProjectPassage {
    using Ids=std::span<const int>;
    using Bucket=std::array<std::uint16_t,4>;
    std::vector<Bucket> buckets_;

    std::size_t slot(Ids seq,std::size_t i) const {
        const std::uint64_t key=(std::uint64_t(seq[i-3])<<36)|(std::uint64_t(seq[i-2])<<18)|std::uint64_t(seq[i-1]);
        return ((key*0x9e3779b97f4a7c15ULL)>>32)&(buckets_.size()-1);
    }
public:
    std::vector<int> ids;
    explicit ProjectPassage(Ids visible) {
        visible=visible.last(std::min<std::size_t>(4096,visible.size()));
        ids.assign(visible.begin(),visible.end());
        buckets_.resize(std::bit_ceil(std::max<std::size_t>(64,ids.size())));
        for (unsigned i=8;i+4<=ids.size();++i) {
            auto& b=buckets_[slot(ids,i)];
            b={std::uint16_t(i),b[0],b[1],b[2]};
        }
    }
    const Bucket& endings(Ids seq) const { return buckets_[slot(seq,seq.size())]; }
};

struct ProjectDraft {
    using Ids=std::span<const int>;
    using Doc=std::shared_ptr<const ProjectPassage>;
    using Clock=std::chrono::steady_clock;
    explicit ProjectDraft(std::string id) : project(std::move(id)) {}
    const std::string project;
    std::atomic<bool> revoked{false};
    std::vector<Doc> snapshot;
    Doc staged;
    unsigned proposed=0,accepted=0,batches=0;
    double index_us=0,query_us=0;

    // Reacquire a recently confirmed passage across a small local edit.
    // This cursor belongs to the request, never to the shared document.
    const ProjectPassage* cursor=nullptr;
    std::size_t next=0,base=0;
    static double elapsed(Clock::time_point t) {
        return std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    }

    Ids propose(Ids output,std::size_t limit) {
        if (revoked || snapshot.empty() || output.size()<8 || !limit) return {};
        auto t=Clock::now();
        unsigned best=0;
        const ProjectPassage* doc=nullptr;
        std::size_t pos=0;
        for (const auto& d:snapshot) {
            for (unsigned p:d->endings(output)) {
                if (!p) continue;
                unsigned n=0;
                while (n<48 && n<p && n<output.size() && d->ids[p-n-1]==output[output.size()-n-1]) ++n;
                const bool near=d.get()==cursor && output.size()>=base && output.size()-base<=16 &&
                                p+5>=next && p<=next+20;
                if (n<(near?4u:8u) || n<=best) continue;
                best=n;
                doc=d.get();
                pos=p;
            }
        }
        query_us+=elapsed(t);
        if (!doc) return {};
        cursor=doc;
        next=pos;
        base=output.size();
        // Give an uncertain match a short probe. A strong alignment can use
        // the full width already reserved by the request's lookup setting.
        auto width=std::min(limit,doc->ids.size()-pos);
        if (best<12) width=std::min<std::size_t>(width,7);
        else if (best<20) width=std::min<std::size_t>(width,15);
        return Ids(doc->ids).subspan(pos,width);
    }

    void observe(unsigned guesses,unsigned kept) {
        ++batches;
        proposed+=guesses;
        accepted+=kept-1;
        if (kept<4) cursor=nullptr;
        next+=kept;
        base+=kept;
    }

    void stage(Ids visible) {
        if (revoked || visible.size()<12) return;
        const auto start=Clock::now();
        staged=std::make_shared<ProjectPassage>(visible);
        index_us=elapsed(start);
    }
};

// One store per authenticated account. Queue's mutex orders opening,
// clearing and publishing. Readers keep immutable passages until release.
class ProjectStore {
    struct Entry {
        std::string project;
        ProjectDraft::Doc doc;
    };
    std::vector<Entry> recent_;
    std::vector<std::weak_ptr<ProjectDraft>> pending_;
public:
    std::shared_ptr<ProjectDraft> open(std::string id) {
        auto d=std::make_shared<ProjectDraft>(std::move(id));
        for (auto p=recent_.rbegin();p!=recent_.rend();++p)
            if (p->project==d->project) d->snapshot.push_back(p->doc);
        std::erase_if(pending_,[](const auto& p) { return p.expired(); });
        pending_.push_back(d);
        return d;
    }

    void publish(ProjectDraft& d) {
        if (d.revoked || !d.staged) return;
        if (recent_.size()==4) recent_.erase(recent_.begin());
        recent_.push_back({d.project,std::move(d.staged)});
    }

    // Empty is reserved for model transitions. Revocation also covers
    // requests still parsing a body, including ones with an empty snapshot.
    void clear(std::string_view id={}) {
        for (auto& p:pending_)
            if (auto d=p.lock(); d && (id.empty() || id==d->project)) d->revoked=true;
        std::erase_if(recent_,[&](const Entry& e) { return id.empty() || id==e.project; });
    }
};

} // namespace ae::draft
