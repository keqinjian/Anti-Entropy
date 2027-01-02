#include "execution/lanes.hpp"
#include "execution/qwen.hpp"
#include "execution/stq_prefix.hpp"
#include "execution/verified_prefix.hpp"
#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using ae::stq::Prefix;
using ae::qwen::TapLayout;

void check(bool ok,const char* failure) {
    if (!ok) throw std::runtime_error(failure);
}

void verification() {
    constexpr int eos=99;
    auto run=[](std::array<int,3> trial,std::array<int,3> target,int kept,int matches) {
        int emitted=0;
        auto result=ae::draft::verify_prefix(trial,[&](int row) {
            check(row==emitted++ && row<kept,"sampled past the committed prefix");
            return target[row];
        },[](int id) { return id==eos; });
        check(result.kept==kept && result.matches==matches && emitted==kept,"trial boundary");
    };
    run({1,2,3},{4,2,3},1,0);
    run({1,2,3},{2,4,3},2,1);
    run({1,2,3},{2,3,4},3,2);
    run({1,2,eos},{2,eos,4},2,2);
}

void continuation() {
    using Source=Prefix::Source;
    Prefix prefix{{1,2,3,4,5},3,4};
    std::array follow{1,2,3,4,5,6};
    auto live=prefix.match(follow,true);
    check(live.source==Source::live && live.rows==5 && live.common_tokens==5 && !live.draft_reused,
          "reuse without proposal");
    live.proposed(7);
    live.proposed(9);
    check(live.draft_reused==4 && live.draft_end==9,"recounted old draft KV");
    auto late=prefix.match(follow,true);
    late.proposed(TapLayout::window+1);
    check(late.draft_reused==2,"anchor did not consume one window slot");
    auto exact_checkpoint=prefix.match(std::array{1,2,3,9},true);
    check(exact_checkpoint.source==Source::checkpoint && exact_checkpoint.rows==3 && exact_checkpoint.common_tokens==3,
          "exact checkpoint match");
    auto branch=prefix.match(std::array{1,2,3,4,9},true);
    check(branch.source==Source::checkpoint && branch.rows==3 && branch.common_tokens==4 && !branch.draft_end,
          "stale draft after rewind or lost history overlap");
    auto gap=[](Prefix::Resume resume) {
        ae::qwen::Completion completion;
        completion.cached_tokens=resume.rows;
        completion.history_common_tokens=resume.common_tokens;
        return completion.history_gap_tokens();
    };
    check(gap(live)==0 && gap(branch)==1,"incorrect history gap after resume");
    auto cold=prefix.match(std::array{1,2,3},true);
    check(cold.source==Source::cold && cold.rows==0 && cold.common_tokens==3,"checkpoint lacks logits");
    check(gap(cold)==3,"lost overlap when replaying the entire prompt");
    auto shorter=prefix.match(std::array{1,2},true);
    check(shorter.source==Source::cold && shorter.rows==0 && shorter.common_tokens==2,"partial history without checkpoint");
    auto unrelated=prefix.match(std::array{9},true);
    check(unrelated.source==Source::cold && unrelated.rows==0 && !unrelated.common_tokens,"unrelated history");
    // A disabled cache or a different principal bypasses match() in Session.
    check(!Prefix::Resume{}.common_tokens && !Prefix{}.match(follow,true).common_tokens,"no selected history");
    prefix.draft_end.reset();
    auto target_only=prefix.match(follow,true);
    check(target_only.source==Source::checkpoint && target_only.rows==3 && target_only.common_tokens==5,
          "target-only prefix supplied draft taps");
    auto target_live=prefix.match(follow,false);
    check(target_live.source==Source::live && target_live.rows==5 && target_live.common_tokens==5,
          "lost target-only extension");
}

int common_tokens(std::span<const int> previous,std::span<const int> next) {
    int count=0;
    for (int id:next) {
        if (size_t(count)==previous.size() || previous[count]!=id) break;
        ++count;
    }
    return count;
}

int retained_draft_rows(int end,int anchor) {
    int count=0;
    // Count actual old positions visible to this anchor, including its own
    // slot in the attention window. The cursor itself is exclusive.
    for (int token=0;token<end;++token)
        if (anchor-token<TapLayout::window) ++count;
    return count;
}

void history_sequence() {
    using Source=Prefix::Source;
    struct Turn {
        const char* name;
        std::vector<int> prompt;
        bool draft;
        Source source;
        int common,rows,draft_end;
        std::vector<int> proposals,committed;
    };
    const std::array turns{
        Turn{"live extension",{1,2,1,2,3,4,5},true,Source::live,6,6,5,{7,9},{6,7,8}},
        Turn{"edit after checkpoint",{1,2,1,2,3,4,5,6,99,8,10},true,Source::checkpoint,8,7,0,{11},{11}},
        Turn{"edit before checkpoint",{1,2,1,99,3,4,5,6,99,8,10},true,Source::cold,3,0,0,{},{12}},
        Turn{"truncate at checkpoint",{1,2,1,99,3,4,5,6,99,8,10},true,Source::cold,11,0,0,{},{13}},
        Turn{"target only extension",{1,2,1,99,3,4,5,6,99,8,10,13,14},false,Source::live,12,12,0,{},{15}},
        Turn{"restore with draft enabled",{1,2,1,99,3,4,5,6,99,8,10,13,14,15,16},true,
             Source::checkpoint,14,13,0,{15},{17}},
    };
    Prefix prefix{{1,2,1,2,3,4},3,5};
    for (const auto& turn:turns) {
        auto expect=[&](bool ok,const char* failure) {
            if (!ok) throw std::runtime_error(std::string(turn.name)+": "+failure);
        };
        const int common=common_tokens(prefix.history,turn.prompt);
        expect(common==turn.common,"fixture overlap");
        auto resume=prefix.match(turn.prompt,turn.draft);
        expect(resume.common_tokens==common,"history overlap");
        expect(resume.source==turn.source && resume.rows==turn.rows,"restorable rows");
        expect(resume.draft_end==turn.draft_end && !resume.draft_reused,"initial draft cursor");
        ae::qwen::Completion completion;
        completion.cached_tokens=resume.rows;
        completion.history_common_tokens=resume.common_tokens;
        expect(completion.history_gap_tokens()==unsigned(common-turn.rows),"history gap");
        const int old_rows=turn.proposals.empty()?0:retained_draft_rows(turn.draft_end,turn.proposals.front());
        for (int pos:turn.proposals) {
            resume.proposed(pos);
            expect(resume.draft_end==pos && resume.draft_reused==old_rows,"draft reuse counted again or lost");
        }
        // Materialize the next synthetic snapshot as a completed request
        // would. These are helper-level checkpoints, not GPU checkpoints or
        // a test of Session's cache eligibility or publication.
        auto history=turn.prompt;
        history.insert(history.end(),turn.committed.begin(),turn.committed.end());
        prefix={std::move(history),int(turn.prompt.size()),
                turn.draft?std::optional<int>(resume.draft_end):std::nullopt};
    }
}

void draft_window_edges() {
    Prefix prefix{std::vector<int>(TapLayout::window+4),TapLayout::window-1,TapLayout::window+2};
    // Deliberately repeated tokens: matching is positional, not a substring search.
    for (size_t i=0;i<prefix.history.size();++i) prefix.history[i]=int(i%13);
    auto follow=prefix.history;
    follow.push_back(1);
    follow.push_back(2);
    const int end=*prefix.draft_end;
    for (int pos:{int(follow.size()),end+TapLayout::window-2,end+TapLayout::window-1}) {
        auto resume=prefix.match(follow,true);
        check(resume.common_tokens==common_tokens(prefix.history,follow) && resume.rows==int(prefix.history.size()),
              "long live extension");
        const int expected=retained_draft_rows(end,pos);
        resume.proposed(pos);
        check(resume.draft_end==pos && resume.draft_reused==expected,"first proposal window boundary");
        resume.proposed(pos+1);
        check(resume.draft_end==pos+1 && resume.draft_reused==expected,"advanced draft cursor recounted rows");
    }
}

void principal_switch() {
    // STQ's principal gate is in Session (CUDA). Exercise the real CPU
    // Qwen history admission contract instead, where a lease exposes both
    // matching and restorable rows; do not pretend to run STQ Session here.
    using namespace ae::qwen::detail;
    Lanes lanes(1);
    const std::array prompt{1,2,1,2};
    const std::array follow{1,2,1,2,3,4};
    {
        Lanes::Lease initial(lanes,prompt,"a");
        auto& h=initial.history();
        h.principal="a";
        h.prompt.assign(prompt.begin(),prompt.end());
        h.live={1,2,1,2,3};
        h.checkpoint=4;
    }
    struct Turn { const char* owner; int previous,rows; bool publish; };
    const std::array turns{Turn{"a",5,5,false},Turn{"b",0,0,true},Turn{"a",0,0,false},Turn{"b",6,6,false}};
    for (const auto& turn:turns) {
        unsigned common=123;
        Lanes::Lease lease(lanes,follow,turn.owner,0,{},&common);
        check(common==unsigned(turn.previous) && lease.matched==size_t(turn.rows),"principal switch prefix admission");
        if (turn.publish) {
            auto& h=lease.history();
            h.principal=turn.owner;
            h.prompt.assign(follow.begin(),follow.end());
            h.live=h.prompt;
            h.checkpoint=int(follow.size());
        }
    }
}
}

int main() {
    verification();
    continuation();
    history_sequence();
    draft_window_edges();
    principal_switch();
}
