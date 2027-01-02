#include "backends/cpu_qsa_index.hpp"
#include "backends/cpu_features.hpp"
#include "backends/cpu_qsa_index_parallel.hpp"
#include "backends/cpu_attention.hpp"

#include <bit>
#include <chrono>
#include <cstdint>
#include <string_view>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace ae::cpu;
constexpr std::size_t W=128,H=4,N=4099;

void check(bool condition,const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}
template<class F> void rejects(F&& f) {
    bool caught=false;
    try { f(); } catch (const std::invalid_argument&) { caught=true; }
    check(caught,"invalid index span accepted");
}

// Independent double reference: raw mean, norm, and complex rotation.
// Selection below uses an unbounded stable sort, not the bounded heap.
using Vector=std::array<double,W>;
Vector transform(Vector x,std::span<const float> gamma,std::size_t p) {
    double norm=0;
    for (auto a:x) norm+=a*a;
    norm=std::sqrt(norm/W+1e-6);
    for (std::size_t i=0;i<W;++i) x[i]=gamma[i]*x[i]/norm;
    for (unsigned i=0;i<32;++i) {
        const double frequency=std::exp(-std::log(1e7)*i/32.);
        const double a=x[i],b=x[32+i];
        x[i]=a*std::cos(p*frequency)-b*std::sin(p*frequency);
        x[32+i]=a*std::sin(p*frequency)+b*std::cos(p*frequency);
    }
    return x;
}
std::vector<Vector> reference_pools(std::span<const float> keys,std::span<const float> norm) {
    std::vector<Vector> pools(keys.size()/(4*W));
    for (std::size_t g=0;g<pools.size();++g) {
        Vector mean{};
        for (std::size_t d=0;d<W;++d)
            for (unsigned t=0;t<4;++t) mean[d]+=double(keys[(g*4+t)*W+d])/4.;
        pools[g]=transform(mean,norm,g*4);
    }
    return pools;
}
std::vector<int> reference_select(const std::vector<Vector>& pools,std::size_t position,
                                  std::span<const float> raw_q,std::span<const float> norm) {
    const auto groups=(position+1)/4;
    if (groups<=512) return {};
    std::array<Vector,H> q{};
    for (unsigned h=0;h<H;++h) {
        std::copy_n(raw_q.data()+h*W,W,q[h].begin());
        q[h]=transform(q[h],norm,position);
    }
    std::vector<std::pair<double,int>> scores;
    for (std::size_t g=0;g<groups;++g) {
        double score=0;
        for (const auto& head:q) {
            double dot=0;
            for (unsigned d=0;d<W;++d) dot+=head[d]*pools[g][d];
            score+=std::max(0.,dot)/std::sqrt(double(W));
        }
        scores.emplace_back(score,int(g));
    }
    std::stable_sort(scores.begin(),scores.end(),[](auto a,auto b){ return a.first>b.first; });
    std::vector<int> selected;
    for (unsigned i=0;i<512;++i) selected.push_back(scores[i].second);
    std::sort(selected.begin(),selected.end());
    return selected;
}
struct State {
    std::vector<float> pools=std::vector<float>(N/4*W,-17.f);
    std::array<float,3*W> tail{};
    QsaHostIndex view() { return {pools,tail}; }
};
void numerical_and_state() {
    std::mt19937 rng(314159);
    auto sample=[&] { return float(int(rng()%2001)-1000)/701.f; };
    std::vector<float> keys(N*W),query(H*W),knorm(W),qnorm(W);
    for (auto& x:keys) x=sample();
    for (auto& x:query) x=sample();
    for (auto& x:knorm) x=1.f+sample()*.2f;
    for (auto& x:qnorm) x=1.f+sample()*.2f;
    const auto ref=reference_pools(keys,knorm);
    auto append=[&](State& state,std::size_t begin,std::size_t end) {
        qsa_index_append(state.view(),begin,std::span(keys).subspan(begin*W,(end-begin)*W),knorm);
    };
    State full,tiled;
    append(full,0,N);
    for (auto [a,b]:{std::pair{0u,1u},{1u,2047u},{2047u,2048u},{2048u,2051u},
                    {2051u,2052u},{2052u,2054u},{2054u,unsigned(N)}}) append(tiled,a,b);
    check(full.pools==tiled.pools && full.tail==tiled.tail,"chunking changed index state");
    double error=0;
    for (std::size_t g=0;g<ref.size();++g)
        for (unsigned d=0;d<W;++d)
            error=std::max(error,std::abs(ref[g][d]-full.pools[g*W+d]));
    // Large text positions amplify FP32 frequency rounding; use an explicit
    // numeric contract for this fixture, not bitwise CUDA equivalence.
    check(error<9e-4,"pool mean/norm/rotation disagreed with FP64");
    check(std::equal(full.tail.begin(),full.tail.begin()+(N%4)*W,keys.end()-(N%4)*W),
          "live tail must remain raw keys");

    std::array<int,512> ids;
    std::array<QsaHostCandidate,512> heap;
    for (std::size_t count:{2047u,2048u,2049u,2050u,2051u,2052u,2053u,2054u,2055u,2056u,4096u,unsigned(N)}) {
        // Later materialized pools may contain anything; only the prefix is
        // visible. Poison them so accidental reads also fail numerically.
        auto poisoned=full.pools;
        std::fill(poisoned.begin()+count/4*W,poisoned.end(),std::numeric_limits<float>::quiet_NaN());
        auto actual=qsa_index_select(poisoned,count-1,query,qnorm,ids,heap);
        auto expected=reference_select(ref,count-1,query,qnorm);
        check(std::equal(actual.begin(),actual.end(),expected.begin(),expected.end()),"rank/causality mismatch");
        check(actual.size()==(count>=2052?512u:0u),"wrong dense-to-sparse transition");
    }

    // Nonzero cursor includes earlier raw keys; discard trial state and replay
    // a shorter suffix. Compare live state only: unused tail slots may differ.
    State committed,replay;
    append(committed,0,2049);
    const auto root=committed;
    auto trial=root;
    append(trial,2049,2064);
    check(trial.pools!=root.pools,"trial did not append");
    check(committed.pools==root.pools && committed.tail==root.tail,"trial changed committed state");
    append(committed,2049,2053);
    append(replay,0,2053);
    check(committed.pools==replay.pools &&
          std::equal(committed.tail.begin(),committed.tail.begin()+W,replay.tail.begin()),
          "restore and replay state differs from cold");
    auto actual=qsa_index_select(committed.pools,2052,query,qnorm,ids,heap);
    check(actual.size()==512,"restored state did not support sparse selection");
    auto expected=reference_select(ref,2052,query,qnorm);
    check(std::equal(actual.begin(),actual.end(),expected.begin(),expected.end()),"restored index ranking differs");

    // Shape errors rejected before any state mutation.
    const auto saved=committed;
    rejects([&]{qsa_index_append(committed.view(),2053,std::span(keys).first(1),knorm);});
    rejects([&]{qsa_index_append(committed.view(),N,std::span(keys).first(4*W),knorm);});
    rejects([&]{qsa_index_append(committed.view(),std::numeric_limits<std::size_t>::max(),
                                 std::span(keys).first(W),knorm);});
    rejects([&]{qsa_index_append(committed.view(),2053,std::span(keys).first(W),std::span(knorm).first(1));});
    check(committed.pools==saved.pools && committed.tail==saved.tail,"bad input mutated index state");
    append(committed,2053,2053);
    check(committed.pools==saved.pools && committed.tail==saved.tail,"empty append mutated index state");
    rejects([&]{qsa_index_select(std::span(full.pools).first(W),2052,query,qnorm,ids,heap);});
    rejects([&]{qsa_index_select(full.pools,2052,query,qnorm,std::span(ids).first(2),heap);});
    rejects([&]{qsa_index_select(full.pools,2052,query,qnorm,ids,std::span(heap).first(2));});
    rejects([&]{qsa_index_select(full.pools,std::numeric_limits<std::size_t>::max(),query,qnorm,ids,heap);});
    std::cout << "FP64 pool max abs error="<<error<<"; 12 causal selection rows and replay agree\n";
}
void ties_and_positive_heads() {
    // The nonrotary channels give exact ties regardless of position. The
    // 513rd group wins on head 0, despite a negative dot on head 1; selecting
    // by sum before per-head ReLU would incorrectly discard it.
    std::vector<float> pools(515*W);
    std::array<float,H*W> q{};
    std::array<float,W> gamma;
    gamma.fill(1);
    std::array<int,512> ids;
    std::array<QsaHostCandidate,512> heap;
    auto select=[&](std::size_t tokens) { return qsa_index_select(pools,tokens-1,q,gamma,ids,heap); };
    auto equal=select(515*4);
    check(equal.size()==512,"all-tie cardinality");
    for (int i=0;i<512;++i) check(equal[i]==i,"ties must favor earlier logical groups");
    q[80]=1;
    q[W+81]=1;
    pools[512*W+80]=1;
    pools[512*W+81]=-100;
    pools[514*W+80]=1000; // future, must not be selected
    auto positive=select(513*4+3);
    for (int i=0;i<511;++i) check(positive[i]==i,"changed tie winner");
    check(positive.back()==512,"per-head positive dot or future cutoff wrong");
    // No query normalization or scratch needed when full causal attention applies.
    q.fill(std::numeric_limits<float>::quiet_NaN());
    check(qsa_index_select(pools,2050,q,gamma,{},{}).empty(),"dense unnecessarily scores index");
    ids.fill(-1);
    bool threw=false;
    try { select(2052); } catch (const std::runtime_error&) { threw=true; }
    check(threw,"nonfinite sparse score was accepted");
    check(std::all_of(ids.begin(),ids.end(),[](int id){return id==-1;}),
          "failed ranking overwrote selected IDs");
    // Finite inputs can still overflow the FP32 RMS. Reject rather than
    // treating an infinite divisor as a zero-valued tie.
    q.fill(std::numeric_limits<float>::max()/4);
    threw=false;
    try { select(2052); } catch (const std::runtime_error&) { threw=true; }
    check(threw,"overflowed finite sparse query RMS accepted");
    check(std::all_of(ids.begin(),ids.end(),[](int id){return id==-1;}),
          "overflowed RMS overwrote selected IDs");
    State state;
    std::array<float,4*W> giant; giant.fill(std::numeric_limits<float>::max()/4);
    threw=false;
    try { qsa_index_append(state.view(),0,giant,gamma); }
    catch (const std::runtime_error&) { threw=true; }
    check(threw,"overflowed finite pooled key RMS accepted");
}
// Exercise the actual selector -> GQA interface at the first sparse row.
// Tied zero scores choose the earliest groups; incomplete tail keys remain
// visible even when the previous complete group was dropped.
void selector_attention_boundary() {
    constexpr std::size_t capacity=2056;
    std::vector<float> pools(capacity/4*W),keys(capacity),values(capacity);
    std::array<float,H*W> query{};
    std::array<float,W> gamma;
    gamma.fill(1.f);
    std::array<int,512> selected;
    std::array<QsaHostCandidate,512> heap;
    std::vector<std::size_t> slots(2051);
    std::vector<float> scores(2051);
    const std::array<float,2> q_gate{};
    std::array<float,1> output{};
    std::array<float,qsa_index_packed_floats> packed;
    for (auto dot:{QsaIndexBlockDot{},qsa_index_block_dot()})
    for (std::size_t count:{2048u,2051u,2052u,2055u}) {
        const auto groups=qsa_index_select(pools,count-1,query,gamma,selected,heap,{dot,packed});
        for (std::size_t t=0;t<capacity;++t)
            values[t]=t<count ? float(t) : std::numeric_limits<float>::quiet_NaN();
        const GqaRow row{count-1,groups};
        const auto visible=gqa_visible_tokens(row);
        double sum=0;
        const auto common=std::min<std::size_t>(count,2048);
        for (std::size_t t=0;t<common;++t) sum+=t;
        if (count<2052) {
            for (std::size_t t=common;t<count;++t) sum+=t;
            check(visible==count,"dense transition visible count");
        } else {
            for (std::size_t t=count-count%4;t<count;++t) sum+=t;
            check(visible==2048+count%4,"sparse transition lost tail");
        }
        gqa_attention({1,1,1},{keys,values},std::span<const GqaRow>(&row,1),q_gate,output,{slots,scores});
        check(std::abs(output[0]-float(.5*sum/visible))<1e-4f,"QSA selection / GQA value transition mismatch");
    }
}
struct Ranking {
    std::array<int,qsa_index_selected> ids{};
    std::array<QsaHostCandidate,qsa_index_selected> heap{};
    std::size_t count=0;
};
bool same_ranking(const Ranking& a,const Ranking& b) {
    if (a.count!=b.count) return false;
    for (std::size_t i=0;i<a.count;++i)
        if (a.ids[i]!=b.ids[i] || a.heap[i].id!=b.heap[i].id ||
            std::bit_cast<std::uint32_t>(a.heap[i].score)!=std::bit_cast<std::uint32_t>(b.heap[i].score))
            return false;
    return true;
}
struct RankingFixture {
    std::vector<float> pools;
    std::array<float,H*W> raw_q;
    std::array<float,W> gamma;
    alignas(32) std::array<float,qsa_index_packed_floats+1> packed;
    std::size_t context;
    RankingFixture(std::size_t count,unsigned seed)
        :pools((count/4+3)*W),context(count) {
        std::mt19937 rng(seed);
        auto random=[&] { return float(int(rng()%2001)-1000)/701.f; };
        std::generate(pools.begin(),pools.end(),random);
        std::generate(raw_q.begin(),raw_q.end(),random);
        for (float& x:gamma) x=.75f+float(rng()%501)/1000.f;
        // Poison every unmaterialized group, even on odd last blocks.
        std::fill(pools.begin()+count/4*W,pools.end(),std::numeric_limits<float>::quiet_NaN());
    }
    void select(Ranking& result,QsaIndexBlockDot dot=nullptr) {
        result.count=qsa_index_select(pools,context-1,raw_q,gamma,result.ids,result.heap,
                                      {dot,std::span(packed).subspan(1)}).size();
    }
};
void accelerated_ranking() {
    check(qsa_index_block_dot(false)==nullptr,"explicit scalar opt-out ignored");
    const auto dot=qsa_index_block_dot();
    check(bool(dot)==supports_avx2(),"QSA index ISA resolver differs from host support");
    if (!dot) {
        std::cout << "QSA AVX2/FMA candidate unavailable; scalar fallback preserved\n";
        return;
    }
    // Compare every valid dot lane, not only the groups that survived the
    // heap. Also ensure direct query packing keeps each scalar normalized
    // component's bit representation at both short and long text positions.
    for (std::size_t groups=1;groups<=qsa_index_dot_groups;++groups) {
        RankingFixture fixture(2052+groups,17+unsigned(groups));
        for (std::size_t pos:{2051u,262143u}) {
            auto q=fixture.raw_q;
            for (std::size_t h=0;h<H;++h) detail::qsa_index_normalize(q.data()+h*W,fixture.gamma,pos);
            auto packed=std::span(fixture.packed).subspan(1);
            detail::qsa_index_pack_query(fixture.raw_q,fixture.gamma,pos,packed.data());
            for (std::size_t h=0;h<H;++h) for (std::size_t d=0;d<W;++d)
                check(std::bit_cast<std::uint32_t>(q[h*W+d])==
                      std::bit_cast<std::uint32_t>(packed[d*H+h]),"packed query changed scalar FP32 transform");
            // Exact extent, no readable future pool or aligned loads promised.
            std::vector<float> keys(fixture.pools.begin(),fixture.pools.begin()+groups*W);
            std::array<float,qsa_index_dot_groups*H> dots; dots.fill(-7.f);
            dot(packed.data(),keys.data(),groups,dots.data());
            check(std::all_of(dots.begin()+groups*H,dots.end(),[](float x){return x==-7.f;}),
                  "candidate wrote unused tail dot lanes");
            for (std::size_t g=0;g<groups;++g) for (std::size_t h=0;h<H;++h) {
                float expected=0;
                for (std::size_t d=0;d<W;++d) expected=std::fma(q[h*W+d],keys[g*W+d],expected);
                check(std::bit_cast<std::uint32_t>(dots[g*H+h])==
                      std::bit_cast<std::uint32_t>(expected),"candidate changed a channel-ordered dot");
            }
        }
    }
    for (unsigned seed:{1922u,44221u,72057u})
        for (std::size_t count:{2048u,2051u,2052u,2055u,2060u,2064u,8192u,16384u,262143u,262144u}) {
            RankingFixture fixture(count,seed);
            Ranking scalar,simd;
            scalar.ids.fill(-1); simd.ids.fill(-1);
            fixture.packed.fill(-5.f);
            const auto original=fixture.raw_q;
            fixture.select(scalar);
            check(std::all_of(fixture.packed.begin(),fixture.packed.end(),[](float x){return x==-5.f;}),
                  "scalar fallback touched candidate scratch");
            fixture.select(simd,dot);
            check(same_ranking(scalar,simd),"QSA candidate changed IDs or heap score bits");
            check(fixture.raw_q==original && fixture.packed[0]==-5.f,"candidate overwrote query or preceding scratch");
            if (count<2052)
                check(simd.ids.front()==-1 && std::all_of(fixture.packed.begin(),fixture.packed.end(),
                      [](float x){ return x==-5.f; }),"candidate changed dense output or scratch");
        }

    RankingFixture fixture(2055,42);
    Ranking scalar,simd;
    fixture.raw_q.fill(0.f);
    std::fill(fixture.pools.begin(),fixture.pools.begin()+513*W,1.f);
    fixture.select(scalar); fixture.select(simd,dot);
    check(same_ranking(scalar,simd),"accelerated tie heap mismatch");
    for (int i=0;i<int(qsa_index_selected);++i) check(simd.ids[i]==i,"accelerated ties not ordered");

    auto fails_without_publish=[&] {
        simd.ids.fill(-1);
        bool failed=false;
        try { fixture.select(simd,dot); } catch (const std::runtime_error&) { failed=true; }
        check(failed && std::all_of(simd.ids.begin(),simd.ids.end(),[](int id){return id==-1;}),
              "invalid candidate input published IDs");
    };
    fixture.raw_q.fill(std::numeric_limits<float>::max()/4);
    fails_without_publish(); // finite query with overflowing RMS
    fixture.raw_q.fill(0.f); fixture.raw_q[80]=1.f;
    fixture.pools[(513-1)*W+80]=std::numeric_limits<float>::max();
    fails_without_publish(); // finite pool with overflowing dot
    fixture.pools[(513-1)*W+80]=std::numeric_limits<float>::quiet_NaN();
    fails_without_publish(); // visible nonfinite pool, not a future row

    rejects([&] { qsa_index_select(fixture.pools,2054,fixture.raw_q,fixture.gamma,simd.ids,simd.heap,
                                  {dot,std::span(fixture.packed).first(1)}); });
    // Dense rows must skip the candidate entirely, even without acceleration scratch.
    check(qsa_index_select(fixture.pools,2050,fixture.raw_q,fixture.gamma,{},{},{dot,{}}).empty(),
          "dense selection requires acceleration scratch");
    std::cout<<"AVX2/FMA exact selection and heap scores: 30 context/seed cases, tie and overflow checks passed\n";
}

// Parallel heap order is scratch only. Compare the selected IDs and the
// exact score bits associated with each retained logical group.
bool same_score_set(Ranking a,Ranking b) {
    if (a.count!=b.count || !std::equal(a.ids.begin(),a.ids.begin()+a.count,b.ids.begin())) return false;
    auto by_id=[](QsaHostCandidate x,QsaHostCandidate y){ return x.id<y.id; };
    std::sort(a.heap.begin(),a.heap.begin()+a.count,by_id);
    std::sort(b.heap.begin(),b.heap.begin()+b.count,by_id);
    return same_ranking(a,b);
}
void parallel_select(RankingFixture& f,Ranking& result,QsaIndexBlockDot dot,ae::Workers& workers,
                     ae::Crew crew,std::span<QsaHostCandidate> extra) {
    result.count=qsa_index_select_parallel(f.pools,f.context-1,f.raw_q,f.gamma,result.ids,result.heap,
                                            {dot,std::span(f.packed).subspan(1)},workers,crew,extra).size();
}
void parallel_ranking() {
    const auto dot=qsa_index_block_dot();
    if (!dot) return;
    ae::Workers workers(8);
    std::vector<QsaHostCandidate> storage(qsa_index_parallel_extra(8)+2,{-1.f,-1});
    auto extra=std::span(storage).subspan(1,storage.size()-2);
    check(qsa_index_parallel_extra(1)==0 && qsa_index_parallel_extra(2)==512 &&
          qsa_index_parallel_extra(4)==3*512 && qsa_index_parallel_extra(8)==7*512,
          "per-worker heap price");
    rejects([&]{qsa_index_parallel_extra(0);});
    for (unsigned seed:{73u,1922u})
        for (std::size_t count:{2048u,2051u,2052u,2055u,2060u,2064u,8192u,65536u,262143u,262144u}) {
            RankingFixture f(count,seed);
            Ranking scalar,result;
            f.select(scalar);
            // Offset crew has a different leader; all partitions must still
            // receive a unique private heap and keep the global IDs.
            for (auto crew:{ae::Crew{0,1},{0,2},{1,5},{0,8}}) {
                result.ids.fill(-1);
                const auto n=crew.end-crew.begin;
                std::fill(extra.begin(),extra.end(),QsaHostCandidate{-1.f,-1});
                const auto used=qsa_index_parallel_extra(n);
                parallel_select(f,result,dot,workers,crew,extra.first(used));
                check(same_score_set(scalar,result),"parallel top-K differs from scalar score set");
                check(storage.front().id==-1 && storage.back().id==-1 &&
                      std::all_of(extra.begin()+used,extra.end(),[](auto c){return c.id==-1;}),
                      "parallel heap overran caller guard or granted extent");
                if (count<2052) check(result.ids.front()==-1,"parallel dense path wrote selected IDs");
            }
        }
    // With fewer than 512 rows per worker, the local lists are not full
    // heaps. Ties over those short lists must select the earliest global IDs.
    RankingFixture f(2055,11);
    f.raw_q.fill(0.f);
    std::fill(f.pools.begin(),f.pools.begin()+513*W,1.f);
    Ranking scalar,result;
    f.select(scalar);
    parallel_select(f,result,dot,workers,{0,8},extra);
    check(same_score_set(scalar,result),"parallel exact ties changed selected IDs");
    for (int i=0;i<int(qsa_index_selected);++i) check(result.ids[i]==i,"parallel tie winner is not earliest");

    // All 512 global winners can come from one worker's range; retaining
    // only K/worker locally would silently drop most of this valid set.
    RankingFixture concentrated(8192,8);
    concentrated.raw_q.fill(0.f); concentrated.raw_q[80]=1.f;
    std::fill(concentrated.pools.begin(),concentrated.pools.begin()+2048*W,0.f);
    for (std::size_t g=1536;g<2048;++g) concentrated.pools[g*W+80]=1.f;
    Ranking concentrated_scalar,concentrated_parallel;
    concentrated.select(concentrated_scalar);
    parallel_select(concentrated,concentrated_parallel,dot,workers,{0,4},extra);
    check(same_score_set(concentrated_scalar,concentrated_parallel),"concentrated local top-K lost winners");
    for (int i=0;i<512;++i) check(concentrated_parallel.ids[i]==1536+i,"concentrated winners dispersed");
    // At long history, an entire global tied top-K fits in the leader's
    // full local heap. Later local queues cannot displace earlier IDs.
    concentrated.raw_q.fill(0.f);
    concentrated.select(concentrated_scalar);
    parallel_select(concentrated,concentrated_parallel,dot,workers,{0,4},extra);
    check(same_score_set(concentrated_scalar,concentrated_parallel),"full local tie heaps differ");
    for (int i=0;i<512;++i) check(concentrated_parallel.ids[i]==i,"full local ties lost earliest IDs");

    rejects([&]{parallel_select(f,result,dot,workers,{0,2},extra.first(511));});
    rejects([&]{parallel_select(f,result,dot,workers,{3,3},extra);});
    rejects([&]{parallel_select(f,result,dot,workers,{0,9},extra);});
    parallel_select(f,result,nullptr,workers,{0,8},{});
    check(same_ranking(scalar,result),"unsupported-ISA parallel fallback changed scalar heap");

    // A bad score in a helper's (not leader's) final range must propagate
    // after joining the crew. No caller IDs published; crew is reusable.
    f.pools[512*W+80]=std::numeric_limits<float>::quiet_NaN();
    result.ids.fill(-1);
    bool failed=false;
    try { parallel_select(f,result,dot,workers,{0,8},extra); }
    catch (const std::runtime_error&) { failed=true; }
    check(failed && std::all_of(result.ids.begin(),result.ids.end(),[](int id){return id==-1;}),
          "parallel helper error published IDs");
    f.pools[512*W+80]=1.f;
    parallel_select(f,result,dot,workers,{0,8},extra);
    check(same_score_set(scalar,result),"parallel crew not reusable after helper error");
    std::cout<<"QSA parallel local heaps: 80 context/seed/crew cases, ties and joined failure passed\n";
}

void benchmark_parallel(unsigned max_workers) {
    const auto dot=qsa_index_block_dot();
    if (!dot) { std::cout<<"AVX2/FMA candidate unavailable\n"; return; }
    if (max_workers!=1 && max_workers!=2 && max_workers!=4 && max_workers!=8)
        throw std::invalid_argument("parallel benchmark worker budget must be 1,2,4 or 8");
    ae::Workers workers(max_workers);
    std::vector<QsaHostCandidate> extra(qsa_index_parallel_extra(max_workers));
    std::vector<unsigned> budgets;
    for (unsigned n=1;n<=max_workers;n*=2) budgets.push_back(n);
    using Clock=std::chrono::steady_clock;
    auto median=[](std::vector<double> samples) {
        std::sort(samples.begin(),samples.end());return samples[samples.size()/2];
    };
    std::cout<<"context,groups,seed,workers,serial_ms,parallel_ms,paired_ratio,paired_min,extra_heap_bytes\n";
    for (unsigned seed:{1922u,44221u,72057u})
        for (std::size_t count:{2052u,2055u,8192u,16384u,65536u,131072u,262143u,262144u}) {
            RankingFixture f(count,seed);
            Ranking scalar,serial,result;
            f.select(scalar);f.select(serial,dot);
            check(same_ranking(scalar,serial),"serial benchmark mismatch");
            for (unsigned n:budgets) {
                parallel_select(f,result,dot,workers,{0,n},std::span(extra).first(qsa_index_parallel_extra(n)));
                check(same_score_set(scalar,result),"parallel benchmark mismatch");
                std::vector<double> base,fast,ratios;
                auto timed=[&](bool parallel) {
                    auto start=Clock::now();
                    if (parallel) parallel_select(f,result,dot,workers,{0,n},std::span(extra).first(qsa_index_parallel_extra(n)));
                    else f.select(serial,dot);
                    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                };
                for (unsigned i=0;i<11;++i) {
                    double a,b;
                    if (i%2) { b=timed(true);a=timed(false); }
                    else { a=timed(false);b=timed(true); }
                    check(same_score_set(serial,result),"timed parallel score set mismatch");
                    base.push_back(a);fast.push_back(b);ratios.push_back(a/b);
                }
                std::cout<<count<<','<<count/4<<','<<seed<<','<<n<<','<<median(base)<<','<<median(fast)<<','
                         <<median(ratios)<<','<<*std::min_element(ratios.begin(),ratios.end())<<','
                         <<qsa_index_parallel_extra(n)*sizeof(QsaHostCandidate)<<'\n';
            }
        }
}
// Optional paired microbenchmark. Compile this test translation unit with
// hardware FMA (for example -mfma -ffp-contract=off on a capable x86 host)
// for a fair scalar baseline; the default portable build is also useful,
// but includes possible software FMA cost. This measures only the selector,
// not complete attention, inference or a real model.
void benchmark() {
    const auto dot=qsa_index_block_dot();
    if (!dot) { std::cout<<"AVX2/FMA candidate unavailable\n"; return; }
    using Clock=std::chrono::steady_clock;
    const auto median=[](std::vector<double> samples) {
        std::sort(samples.begin(),samples.end());
        return samples[samples.size()/2];
    };
    std::cout<<"context,groups,seed,scalar_ms,candidate_ms,paired_ratio,paired_min\n";
    for (unsigned seed:{1922u,44221u,72057u})
        for (std::size_t count:{2052u,2055u,2060u,8192u,16384u,65536u,131072u,262143u,262144u}) {
            RankingFixture f(count,seed);
            Ranking scalar,simd;
            f.select(scalar); f.select(simd,dot);
            check(same_ranking(scalar,simd),"benchmark candidate mismatch");
            std::vector<double> base,fast,ratios;
            auto timed=[&](Ranking& result,QsaIndexBlockDot step) {
                const auto start=Clock::now(); f.select(result,step);
                return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            };
            for (unsigned i=0;i<11;++i) {
                double a,b;
                if (i%2) { b=timed(simd,dot); a=timed(scalar,nullptr); }
                else { a=timed(scalar,nullptr); b=timed(simd,dot); }
                check(same_ranking(scalar,simd),"timed candidate mismatch");
                base.push_back(a); fast.push_back(b); ratios.push_back(a/b);
            }
            std::cout<<count<<','<<count/4<<','<<seed<<','<<median(base)<<','<<median(fast)<<','
                     <<median(ratios)<<','<<*std::min_element(ratios.begin(),ratios.end())<<'\n';
        }
}
} // namespace
int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string_view(argv[1])=="--benchmark") { benchmark(); return 0; }
        if (argc==3 && std::string_view(argv[1])=="--benchmark-parallel") {
            std::string_view n=argv[2];
            if (n!="1" && n!="2" && n!="4" && n!="8") throw std::invalid_argument("invalid worker budget");
            benchmark_parallel(unsigned(n[0]-'0')); return 0;
        }
        if (argc!=1) throw std::invalid_argument("usage: ae_cpu_qsa_index_test [--benchmark | --benchmark-parallel 1|2|4|8]");
        numerical_and_state();
        ties_and_positive_heads();
        selector_attention_boundary();
        accelerated_ranking();
        parallel_ranking();
        std::cout << "Host QSA index numeric, layout, causal and selection checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what()<<'\n';
        return 1;
    }
}
