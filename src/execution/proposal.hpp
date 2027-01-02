#pragma once
#include "execution/draft_policy.hpp"
#include "execution/project_draft.hpp"

namespace ae::draft {

// Price whole blocks against the observed fallback cost per committed token.
// Probe again after a bounded cooldown so changes in the answer can pay off.
struct BlockSchedule {
    unsigned batches=0,accepted=0,proposed=0,committed=0,debt=0;
    std::size_t retry=0,through=0;
    unsigned pause=32,interval=0;
    unsigned native_tokens=0,pauses=0;
    double cost_ms=0,parallel_ms=0,native_ms=0,saved_ms=0;
    double fallback_ms=0;
    double success=0,trial=0;
    void sample(unsigned hits,unsigned guesses) {
        success=success*.75+hits;
        trial=trial*.75+guesses;
    }
    // Wide drafts can repay their larger fixed cost on predictable spans.
    bool promising() const { return !trial || (success+1)*4>=(trial+2)*3; }
    void start(std::size_t prompt,bool mtp) {
        *this={};
        retry=prompt+(mtp?12:4);
    }
    void fallback(double elapsed,unsigned kept) {
        // Average time and useful work together. A single rejection must
        // not outweigh a full, equally expensive MTP window.
        const auto prior=std::min(native_tokens,16u);
        fallback_ms=(fallback_ms*prior+elapsed)/(prior+kept);
        native_tokens+=kept;
        native_ms+=elapsed;
    }
    bool ready(std::size_t pos,std::size_t left) const { return pos>=retry && left>=8; }
    void account(std::size_t pos,unsigned hits,unsigned kept,double elapsed,unsigned width) {
        ++batches;
        accepted+=hits;
        proposed+=width-1;
        committed+=kept;
        through=pos;
        parallel_ms+=elapsed;
        if (fallback_ms && elapsed>0) saved_ms+=kept*fallback_ms-elapsed;
    }
    void observe(std::size_t pos,unsigned hits,unsigned kept,double elapsed=0,unsigned width=8) {
        account(pos,hits,kept,elapsed,width);
        unsigned cooldown=pause;
        if (fallback_ms && elapsed>0) {
            cost_ms+=elapsed;
            interval+=kept;
            // Price the entire burst, including tap catch-up and rollback.
            // Stop early once it has wasted a native half-window.
            const double loss=cost_ms/fallback_ms-interval;
            if (interval<16 && loss<4) return;
            interval=0;
            cost_ms=0;
            if (loss<=0) {
                pause=32;
                return;
            }
            // Spread a losing probe over at least 20x its excess cost.
            cooldown=std::max(pause,unsigned(std::min(1024.,20*loss)));
        } else {
            debt=kept>=4 ? 0 : debt+4-kept;
            if (debt<5) return;
            debt=0;
        }
        ++pauses;
        retry=pos+kept+cooldown;
        pause=std::min(cooldown*2,1024u);
    }
};

// Both widths reveal the first four rows. Only wide windows tell us how
// many additional tokens to expect *given* that the first four survived.
struct VerifyWidth {
    std::array<unsigned,9> counts{};
    std::array<double,9> price{};
    double short_ms=0,wide_ms=0,extra=0,base=0,full=0;
    unsigned short_run=0,tails=0;
    int choose() const {
        if (!base || short_run>=8) return 8;
        if (!wide_ms) return base<4 && !short_ms ? 4 : 8;
        if (!short_ms) return base+extra<4 ? 4 : 8;
        return short_ms*(base+full*extra)<wide_ms*base ? 4 : 8;
    }
    void observe(int width,int kept,double elapsed) {
        auto mean=[](double& v,double x) { if (x>0) v=v ? v*0.8+x*0.2 : x; };
        ++counts[width];
        mean(price[width],elapsed);
        if (width!=4 && width!=8) return;
        full=base ? full*0.8+0.2*(kept>=4) : double(kept>=4);
        mean(base,std::min(4,kept));
        if (width==4) {
            mean(short_ms,elapsed);
            short_run+=kept==4 ? 4 : 0;
        } else {
            short_run=0;
            mean(wide_ms,elapsed);
            if (kept>=4) extra=tails++ ? extra*0.8+0.2*(kept-4) : kept-4;
        }
    }
};

// Learn conditional survival from the visible prefix only. After a rejection
// the remaining logits describe the wrong history and cannot train the bins.
struct DraftYield {
    using Margins=std::array<float,7>;
    struct Bin { unsigned hits=0,trials=0; };
    std::array<Bin,6> bins{};
    static int bucket(float d) { return (d>=.5f)+(d>=1)+(d>=2)+(d>=4)+(d>=8); }
    void observe(const Margins& gaps,int hits,int rows) {
        for (int i=0;i<rows-1 && i<=hits;++i) {
            auto& b=bins[bucket(gaps[i])];
            ++b.trials;
            b.hits+=i<hits;
        }
    }
    int choose(const Margins& gaps,const VerifyWidth& cost) const {
        if (!cost.short_ms || !cost.wide_ms) return cost.choose();
        double p=1,base=1,extra=0;
        for (int i=0;i<7;++i) {
            auto b=bins[bucket(gaps[i])];
            p*=(b.hits+1.)/(b.trials+2.);
            (i<3 ? base : extra)+=p;
        }
        return cost.short_ms*(base+extra)>cost.wide_ms*base ? 8 : 4;
    }
    // Maximize committed tokens per millisecond, including the anchor.
    // Probe a new shape only if its predicted yield can repay the extra graph.
    int select(const Margins& gaps,const VerifyWidth& cost,int left) const {
        if (left<4) return 2;
        if (!cost.short_ms || !cost.wide_ms) return left<8 ? 4 : cost.choose();
        double best=0,p=1,tokens=1;
        int width=4;
        for (int n=2;n<=std::min(left,8);++n) {
            auto b=bins[bucket(gaps[n-2])];
            p*=(b.hits+1.)/(b.trials+2.);
            tokens+=p;
            if (n!=2 && n!=4 && n!=8) continue;
            double ms=cost.price[n];
            if (!ms) {
                const double slope=std::clamp((cost.wide_ms-cost.short_ms)/4,0.,cost.short_ms/6);
                ms=(cost.short_ms+(n-4)*slope)*1.06;
            }
            if (tokens>best*ms) {
                best=tokens/ms;
                width=n;
            }
        }
        return width;
    }
};

// STQ pays a one-time prompt catch-up on the first proposal. Its wall time
// stays in the ledger, but is not the marginal cost of the next window.
struct WindowSchedule {
    enum class Backoff { adaptive,legacy,off };
    VerifyWidth width;
    double credit=0,cold_ms=0,short_ms=0;
    unsigned samples=0,delay=12;
    void observe(BlockSchedule& plan,std::size_t pos,unsigned hits,unsigned kept,
                 double elapsed,unsigned rows,Backoff backoff) {
        if (rows<=4) short_ms+=elapsed;
        const bool cold=!plan.batches;
        if (cold) cold_ms=elapsed;
        if (backoff==Backoff::legacy) {
            width.observe(rows,kept,elapsed);
            return plan.observe(pos,hits,kept,elapsed,rows);
        }
        // First use of each shape may include CUDA graph construction.
        // Keep that latency in the ledger but out of the marginal price.
        const bool capture=!width.counts[rows];
        width.observe(rows,kept,capture ? 0 : elapsed);
        plan.account(pos,hits,kept,elapsed,rows);
        if (capture || backoff==Backoff::off || !plan.fallback_ms) return;

        // Carry savings across burst boundaries. Limit both the credit and
        // the penalty of a timing outlier in units of autoregressive tokens.
        credit=std::min(4.,credit+std::max(-2.,kept-elapsed/plan.fallback_ms));
        if (credit>=2) delay=12;
        if (++samples<6 || credit>-4) return;
        ++plan.pauses;
        plan.retry=pos+kept+delay;
        delay=std::min(48u,delay*2);
        credit=0;
        samples=0;
    }
};

// Predict all columns from the preceding complete rows. Fold each run of
// decimal tokens into one field so that e.g. 99 -> 100 cannot shift a row.
class ColumnDraft {
    using Ids=std::span<const int>;
    struct Field {
        int value; // negative values encode non-digit token ids
        unsigned width;
        bool operator==(const Field&) const = default;
    };
    std::array<int,7> guesses_;
    std::size_t retry_=0;
    std::size_t prompt_;
    Ids digits_;

    static Field project(const Field* f,int p,int available) {
        const auto a=*f,b=f[-p],c=f[-2*p];
        if (a==b) return a;
        for (int k=2;k<=10 && k*p<=available;++k)
            if (a==f[-k*p]) return f[-(k-1)*p];
        if (a.value<0 || b.value<0 || c.value<0) return a;
        int step=a.value-b.value;
        const int delta=step-(b.value-c.value);
        if (delta) {
            if (available<3*p || f[-3*p].value<0 || b.value-c.value-(c.value-f[-3*p].value)!=delta)
                return a;
            step+=delta;
        }
        const int next=a.value+step;
        return next>=0 && next<100000000 ? Field{next,a.width} : a;
    }

public:
    ColumnDraft(std::size_t prompt,Ids digits):prompt_(prompt),digits_(digits) {}

    Ids propose(Ids history,std::size_t limit) {
        if (limit<guesses_.size()) return {};
        const auto output=history.subspan(prompt_);
        const auto digits=digits_;
        if (output.size()<24 || output.size()<retry_ || digits.size()!=10) return {};
        std::array<Field,320> fields;
        int n=0;
        for (int id:output.last(std::min(output.size(),fields.size()))) {
            const auto d=int(std::find(digits.begin(),digits.end(),id)-digits.begin());
            if (d==10) fields[n++]={-1-id,1};
            else if (n && fields[n-1].value>=0) {
                auto& last=fields[n-1];
                if (++last.width>8) return {};
                last.value=10*last.value+d;
            } else fields[n++]={d,1};
        }
        const auto partial=fields[n-1].value>=0 ? fields[--n].width : 0u;
        for (int p=4;p<=std::min(96,n/3);++p) {
            int changes=0,columns=0;
            unsigned span=0;
            for (int j=n-p;j<n;++j) {
                const auto a=fields[j],b=fields[j-p],c=fields[j-2*p];
                span+=a.width;
                if (a==b && a==c) continue;
                if (a.value>=0 && b.value>=0 && c.value>=0) ++columns;
                else if (++changes>p/4) break;
            }
            if (!columns || changes>p/4 || span<8) continue;
            unsigned count=0;
            for (int j=n-p;j<n && count<guesses_.size();++j) {
                const auto f=project(fields.data()+j,p,j);
                if (f.value<0) {
                    if (j==n-p && partial) break;
                    guesses_[count++]=-1-f.value;
                    continue;
                }
                int scale=1;
                for (unsigned i=1;i<f.width;++i) scale*=10;
                if (f.value>=10*scale) scale*=10;
                unsigned prefix=j==n-p ? partial : 0;
                for (;scale && count<guesses_.size();scale/=10) {
                    const int id=digits[f.value/scale%10];
                    if (!prefix) guesses_[count++]=id;
                    else if (id!=output[output.size()-prefix--]) return {};
                }
                if (prefix) return {};
            }
            if (count==guesses_.size()) return guesses_;
        }
        return {};
    }
    void observe(Ids history,Ids kept) { if (kept.size()<3) retry_=history.size()+1-prompt_+32; }
};

// Proposal sources own no target state. Exactly one receives the verdict,
// after verification and rollback. A miss leaves the native drafter available.
class Proposals {
    using Ids=std::span<const int>;
    enum class Pick { none, source, records, project, parallel };
    Pick pick_=Pick::none;
    RecordDraft records_;
    ColumnDraft columns_;
    Ids digits_;
    ProjectDraft* project_;
    std::size_t prompt_;
    unsigned offered_=0;

public:
    SourceLookup source;

    Proposals(std::size_t prompt,Ids digits,ProjectDraft* project,bool extend)
        : columns_(prompt,digits),digits_(digits),project_(project),prompt_(prompt),source(extend) {}

    // History ends with the committed seed. The proposal may borrow history
    // or backend scratch until the caller appends the next verification block.
    Ids propose(Ids history,std::size_t limit,bool mtp,bool probe,Ids prepared={}) {
        pick_=Pick::none;
        if (!limit) return {};
        auto select=[&](Pick kind,Ids ids) {
            pick_=kind;
            offered_=unsigned(std::min(limit,ids.size()));
            return ids.first(offered_);
        };
        if (!prepared.empty()) return select(Pick::none,prepared);
        if (auto ids=source.propose(history,limit,prompt_,mtp,probe); !ids.empty())
            return select(Pick::source,ids);
        const auto output=history.subspan(prompt_);
        if (project_) return select(Pick::project,project_->propose(output,limit));
        if (auto ids=columns_.propose(history,limit); !ids.empty()) return select(Pick::parallel,ids);
        if (limit>=7 && !digits_.empty()) {
            if (auto ids=records_.propose(output,digits_); !ids.empty()) return select(Pick::records,ids);
        }
        return {};
    }

    void observe(Ids history,Ids committed) {
        if (pick_==Pick::source) return source.observe(history,committed);
        source.pause();
        if (pick_==Pick::records) records_.observe(history.size()+1-prompt_,int(committed.size()));
        if (pick_==Pick::project) project_->observe(offered_,unsigned(committed.size()));
        if (pick_==Pick::parallel) columns_.observe(history,committed);
    }
};
} // namespace ae::draft
