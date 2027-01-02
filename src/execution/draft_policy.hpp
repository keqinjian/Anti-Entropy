#pragma once
#include "execution/draft_confidence.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace ae::draft {

// Only actual solo verification steps enter this controller. Use the
// first guess to compare depths on equal footing, even when both are
// rejected. A short cooldown avoids paying for an unproductive draft.
class DraftDepth {
    static constexpr unsigned window=16;
    unsigned depth_=1, trials_=0, hits_=0, pair_trials_=0, pairs_=0;
public:
    unsigned next() const { return depth_; }
    void observe(unsigned guesses,unsigned committed) {
        // The cost gate can shorten a pair. Its first guess still has a
        // verdict, but the omitted second guess is neither a hit nor a miss.
        if (guesses!=depth_ && !(depth_==2 && guesses==1)) return;
        hits_+=committed>=2;
        if (guesses==2) {
            ++pair_trials_;
            pairs_+=committed>=3;
        }
        if (++trials_==window) {
            if (!depth_) depth_=1;
            else if (hits_<=4) depth_=0;
            else if (depth_==1 && hits_>=12) depth_=2;
            else if (depth_==2 && hits_<10) depth_=1;
            trials_=hits_=0;
        }
        if (depth_==2 && pair_trials_==window && pairs_<5) {
            depth_=1;
            trials_=hits_=0;
        }
        if (depth_!=2 || pair_trials_==window) pair_trials_=pairs_=0;
    }
};

// Small-context copy drafts. Equally long matches must agree on the proposed
// continuation. This avoids picking the last of many near-identical records.
inline std::span<const int> consensus(std::span<const int> prompt, std::span<const int> tail,
                                      std::size_t limit) {
    if (limit < 2 || tail.size() < 3) return {};
    std::span<const int> guess;
    const auto anchor = std::min<std::size_t>(tail.size(), 16);
    std::size_t best = 2;
    for (std::size_t pos = 3; pos < prompt.size(); ++pos) {
        std::size_t n = 0;
        while (n < anchor && n < pos && prompt[pos-1-n] == tail[tail.size()-1-n]) ++n;
        if (n < 3 || n < best) continue;
        const auto candidate = prompt.subspan(pos, std::min(limit, prompt.size()-pos));
        if (n > best) {
            best = n;
            guess = candidate;
        } else {
            const auto same = std::mismatch(guess.begin(), guess.end(), candidate.begin(), candidate.end());
            guess = guess.first(same.first - guess.begin());
        }
    }
    return guess;
}

// Three 18-bit vocabulary IDs fit in one key. Index only committed inputs.
// An incorrect continuation costs time, never a change in target sampling.
class Lookup {
    std::unordered_map<uint64_t,size_t> index_;
    size_t next_=3;
public:
    std::span<const int> propose(std::span<const int> ids,size_t limit,size_t source,size_t anchor=8) {
        if (!limit || ids.size()<4) return {};
        auto key=[&](size_t n) {
            return (uint64_t(ids[n-3])<<36) | (uint64_t(ids[n-2])<<18) | ids[n-1];
        };
        const auto end=source?source:ids.size();
        for (;next_<end;++next_) index_[key(next_)]=next_;
        auto it=index_.find(key(ids.size()));
        if (it==index_.end()) return {};
        size_t pos=it->second;
        // With a native drafter, reserve longer windows for copied source
        // passages. Generated JSON often repeats keys but changes the values.
        if (source && (pos<anchor || source-pos<limit ||
                       !std::equal(ids.end()-anchor,ids.end()-3,ids.begin()+pos-anchor))) return {};
        return ids.subspan(pos,std::min(limit,ids.size()-pos));
    }
};

// Fixed-width records can agree on most columns while their values change.
// Look only at committed output. The target still verifies every prediction.
class RecordDraft {
    using Ids=std::span<const int>;
    std::array<int,7> guesses_{};
    std::size_t retry_=0;

    static int predict(Ids ids,std::size_t j,std::size_t p,Ids digits) {
        const int last=ids[j];
        if (last==ids[j-p]) return last;
        // Learn cyclic fields from the most recent matching transition.
        for (std::size_t k=1;k<=10 && k*p<=j;++k)
            if (ids[j-k*p]==last) return ids[j-(k-1)*p];
        // Extrapolate counters in digit space, independent of token numbering.
        auto digit=[&](int id) { return std::find(digits.begin(),digits.end(),id)-digits.begin(); };
        const auto a=digit(last),b=digit(ids[j-p]),c=digit(ids[j-2*p]);
        const auto next=a+(a-b);
        return a<10 && b<10 && c<10 && a-b==b-c && next>=0 && next<10 ? digits[next] : last;
    }

public:
    Ids propose(Ids ids,Ids digits) {
        if (ids.size()<retry_ || digits.size()!=10) return {};
        const auto n=ids.size();
        for (std::size_t p=8;p<=std::min<std::size_t>(96,n/3);++p) {
            std::size_t changes=0;
            for (auto j=n-p;j<n;++j)
                if ((ids[j]!=ids[j-p] || ids[j]!=ids[j-2*p]) && ++changes>p/4) break;
            if (!changes || changes>p/4) continue;
            for (std::size_t i=0;i<guesses_.size();++i)
                guesses_[i]=predict(ids,n-p+i,p,digits);
            return guesses_;
        }
        return {};
    }
    void observe(std::size_t n,int kept) { if (kept<3) retry_=n+32; }
};

// An output can follow a source passage except for local edits. Remember
// substitutions by index into this request's committed history. Once three
// following tokens align, learn the width on both sides of the edit.
class SourceLookup {
    using Ids = std::span<const int>;
    struct Edit {
        std::size_t from = 0, to = 0;
        unsigned removed = 1, inserted = 1;
    };
    Lookup index_;
    static constexpr unsigned slots = 4;
    std::array<Edit, slots> edits_{};
    unsigned hand_ = 0, pending_ = slots;
    std::size_t cursor_ = 0, start_ = 0, end_ = 0, base_ = 0, cooldown_ = 0;
    bool retry_ = false, extend_ = false;
    std::size_t period_ = 0, confirmed_ = 0;
    std::vector<int> path_;
    std::vector<std::size_t> after_;

    // observe() runs before the last token is appended. Delay reading
    // the replacement until propose() can see the committed history.
    void realign(Ids ids) {
        if (pending_==slots) return;
        auto& e=edits_[pending_];
        constexpr unsigned width=8, anchor=3;
        const auto span=ids.size()-e.to;
        for (unsigned j=1;j<=width && j+anchor<=span;++j) {
            for (unsigned i=1;i<=width && e.from+i+anchor<=end_;++i) {
                if (!std::equal(ids.begin()+e.from+i,ids.begin()+e.from+i+anchor,ids.begin()+e.to+j)) continue;
                e.removed=i;
                e.inserted=j;
                if (e.from+i+span-j<=end_ &&
                    std::equal(ids.begin()+e.to+j+anchor,ids.end(),ids.begin()+e.from+i+anchor))
                    cursor_=e.from+i+span-j;
                pending_=slots;
                return;
            }
        }
        // A single nearby token justifies a short probe. Only the full
        // anchor above fixes the widths of a substitution.
        if (span>=width+anchor) {
            if (extend_) e={};
            pending_=slots;
        } else if (extend_ && span>=2) {
            for (unsigned i=1;i<=width && e.from+i<end_;++i) {
                if (ids[e.from+i]!=ids.back()) continue;
                cursor_=e.from+i+1;
                break;
            }
        }
    }

    Ids repeat(Ids pattern, std::size_t limit) {
        path_.resize(limit);
        for (std::size_t i = 0; i < limit; ++i) path_[i] = pattern[i % pattern.size()];
        period_=pattern.size();
        return path_;
    }

    // after_[i] maps an accepted prefix of i+1 guesses back to the
    // original passage even when a substitution changed its length.
    Ids follow(Ids ids,std::size_t limit) {
        if (!hand_) return ids.subspan(start_,std::min(limit,end_-start_));
        path_.clear();
        after_.clear();
        for (auto p=start_;p<end_ && path_.size()<limit;) {
            auto pick=std::find_if(edits_.begin(),edits_.end(),[&](const Edit& e) {
                return e.from && p+e.removed<=end_ &&
                        std::equal(ids.begin()+e.from,ids.begin()+e.from+e.removed,ids.begin()+p);
            });
            if (pick==edits_.end()) {
                path_.push_back(ids[p++]);
                after_.push_back(p);
            } else {
                if (pick->inserted>limit-path_.size()) {
                    if (path_.empty()) return {};
                    break;
                }
                path_.insert(path_.end(),ids.begin()+pick->to,ids.begin()+pick->to+pick->inserted);
                p+=pick->removed;
                after_.resize(path_.size(),p);
            }
        }
        return path_;
    }

public:
    explicit SourceLookup(bool extend=false):extend_(extend) {}

    // The final two IDs are tentative. Query the prompt index without
    // advancing the edit cursor or indexing any part of the draft.
    Ids after_pair(Ids ids,std::size_t prompt) {
        return index_.propose(ids,5,prompt,5);
    }

    Ids propose(Ids ids, std::size_t limit, std::size_t prompt, bool with_mtp, bool probe=false) {
        start_=0;
        period_=0;
        if (!limit) return {};
        base_=ids.size();
        end_=prompt;
        realign(ids);
        if (cursor_>=prompt) cursor_=0;
        if (cursor_) {
            start_=cursor_;
            if ((probe || extend_) && (retry_ || pending_!=slots)) limit=std::min<std::size_t>(limit,2);
            return follow(ids, retry_ ? std::min<std::size_t>(4,limit) : limit);
        }
        // A short match is stronger when it covers the entire response.
        const auto initial=base_-prompt;
        if (extend_ && initial>=4 && initial<11 && limit>=7) {
            auto head=index_.propose(ids,limit,prompt,initial);
            if (!head.empty()) {
                start_=std::size_t(head.data()-ids.data());
                return follow(ids,limit);
            }
        }
        auto match=index_.propose(ids,limit,with_mtp?prompt:0);
        // Probe repeated output briefly. A pair of JSON records with
        // matching keys is poor evidence for a third identical record.
        if (match.empty() && with_mtp && base_>=cooldown_) {
            const auto written=base_-prompt;
            for (std::size_t p=8;p<=std::min<std::size_t>(64,written/2);++p) {
                if (!std::equal(ids.end()-p,ids.end(),ids.end()-2*p)) continue;
                const bool stable=confirmed_==p || (written>=3*p && std::equal(ids.end()-p,ids.end(),ids.end()-3*p));
                return repeat(ids.last(p),stable?limit:std::min<std::size_t>(4,limit));
            }
        }
        if (match.empty()) return {};
        const auto pos=std::size_t(match.data()-ids.data());
        // A fresh eight-token match can end exactly where the source and
        // answer diverge. Two guesses plus the target's bonus token prove
        // alignment on the next turn without starting a speculative cursor.
        if (probe && match.size()>2 && (base_<11 || pos<11 ||
                !std::equal(ids.end()-11,ids.end()-8,ids.begin()+pos-11)))
            return match.first(2);
        if (match.size()>7 && (pos<8 || !std::equal(ids.end()-8,ids.end()-3,ids.begin()+pos-8))) {
            match=match.first(7);
            limit=7;
        }
        if (pos+match.size()==base_ && match.size()>7 && match.size()<limit)
            return repeat(match,limit);
        if (pos+std::max<std::size_t>(32,match.size())>prompt) return match;
        start_=pos;
        // Ask for a short proof of alignment before spending a full window.
        if (with_mtp && limit>15 && (base_-prompt<12 || pos<12 ||
                !std::equal(ids.end()-12,ids.end()-8,ids.begin()+pos-12)))
            limit=std::min<std::size_t>(7,limit);
        return follow(ids,limit);
    }

    void pause() { cursor_=0; retry_=false; }

    void observe(Ids ids,Ids committed) {
        confirmed_=period_ && committed.size()>path_.size()?period_:0;
        if (period_ && committed.size()<3) cooldown_=base_+32;
        if (!start_) return;
        const auto accepted=committed.size()-1;
        // An edit can land exactly on a verification boundary. The active
        // cursor proves alignment even if the first candidate is rejected.
        const bool boundary=extend_ && cursor_ && !accepted && pending_==slots;
        if ((!cursor_ && accepted<3) || (!accepted && retry_)) return pause();
        retry_=!accepted && !boundary;
        if (retry_) {
            cursor_=start_;
            return;
        }
        const auto pos=boundary || after_.empty()?start_+accepted:after_[accepted-1];
        cursor_=pos+1;
        if (pos>=end_ || pending_!=slots) return;
        auto it=std::find_if(edits_.begin(),edits_.end(),[&](const Edit& e) {
            return e.from && ids[e.from]==ids[pos];
        });
        // A previous substitution may no longer apply outside its scope.
        if (ids[pos]==committed.back()) {
            if (it!=edits_.end()) *it={};
            return;
        }
        if (it==edits_.end() && accepted<3 && !boundary) return;
        pending_=it==edits_.end()?hand_++%slots:unsigned(it-edits_.begin());
        edits_[pending_]={pos,base_+accepted};
    }
};

// Extend a retained MTP pair on the same target path. An aligned source
// can fill the seven-guess graph. Otherwise use at most one continuation
// from the committed output. A bounded reverse scan needs no second index.
struct DraftContinuation {
    using Ids=std::span<const int>;
    static Ids propose(SourceLookup& source,Ids ids,std::size_t prompt,std::size_t limit,float score) {
        if (limit<3) return {};
        if (limit>=7) {
            auto suffix=source.after_pair(ids,prompt);
            if (!suffix.empty()) return suffix;
        }
        if (score<.5f) return {};
        const auto output=ids.subspan(prompt,ids.size()-prompt-2);
        const auto recent=output.last(std::min<std::size_t>(output.size(),1024));
        unsigned matches=0;
        std::size_t first=0;
        bool consistent=true;
        for (auto end=recent.size();end>1 && matches<8;) {
            --end;
            if (recent[end-1]!=ids.back()) continue;
            if (end>=3 && std::equal(ids.end()-3,ids.end(),recent.begin()+end-3))
                return recent.subspan(end,1);
            if (!matches++) first=end;
            else if (recent[first]!=recent[end]) consistent=false;
        }
        return matches>=2 && consistent ? recent.subspan(first,1) : Ids{};
    }
};
} // namespace ae::draft
