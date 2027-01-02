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
    check(live.source==Source::live && live.rows==5 && !live.draft_reused,"reuse without proposal");
    live.proposed(7);
    live.proposed(9);
    check(live.draft_reused==4 && live.draft_end==9,"recounted old draft KV");
    auto late=prefix.match(follow,true);
    late.proposed(TapLayout::window+1);
    check(late.draft_reused==2,"anchor did not consume one window slot");
    auto branch=prefix.match(std::array{1,2,3,9},true);
    check(branch.source==Source::checkpoint && branch.rows==3 && !branch.draft_end,"stale draft after rewind");
    check(prefix.match(std::array{1,2,3},true).source==Source::cold,"checkpoint lacks logits");
    prefix.draft_end.reset();
    check(prefix.match(follow,true).source==Source::checkpoint,"target-only prefix supplied draft taps");
    check(prefix.match(follow,false).source==Source::live,"lost target-only extension");
}
}

int main() {
    verification();
    continuation();
}
