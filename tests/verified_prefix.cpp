#include "execution/qwen.hpp"
#include "execution/stq_prefix.hpp"
#include "execution/verified_prefix.hpp"
#include <array>
#include <stdexcept>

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
}

int main() {
    verification();
    continuation();
}
