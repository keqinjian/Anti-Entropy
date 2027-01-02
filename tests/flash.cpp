#include "flash/layers.hpp"
#include "flash/matrix.hpp"
#include "flash/matrix_int8.hpp"
#include "flash/runtime_state.hpp"
#include "flash/panel_plan.hpp"
#include "flash/slots.hpp"
#include "codec/expert_admission.hpp"
#include "planner/expert_quote.hpp"
#include "planner/stage_cost.hpp"

#include <bit>
#include <chrono>
#include <limits>
#include <random>
#include <fstream>
#include <iostream>
#include <map>

// A short guest cancels after two layers of a split 3,148-token prompt.
// The returning owner has no marks left. Layer 3 must see just 3,072 rows.
using ae::flash::detail::PrefillTiles;
static_assert(ae::kv_extent(ae::KvStorage::prefix16,2048)==2048*512);
static_assert(ae::kv_extent(ae::KvStorage::prefix16,2049)==2048*512+256);
constexpr PrefillTiles resume{0,3148,8192,3072};
static_assert(resume.count()==2 && resume.rows(0)==3072 && resume.rows(resume.start(1))==76);
constexpr ae::flash::detail::PrefixMark cuts[]={{33536}};
constexpr PrefillTiles branch{8192,33614,8192,0,cuts};
static_assert(branch.count()==5 && branch.start(3)==32768 && branch.rows(32768)==768);
static_assert(branch.start(4)==33536 && branch.rows(33536)==78);
constexpr auto stagger=[] {
    PrefillTiles grid(0,33614,4096,0,cuts);
    grid.prime_rear();
    return grid;
}();
static_assert(stagger.count()==11 && stagger.rows(0)==1536 && stagger.rows(1536)==2560);
static_assert(stagger.start(2)==4096 && stagger.start(10)==33536 && stagger.rows(33536)==78);
constexpr PrefillTiles full{0,16384,8192,8192};
static_assert(full.count()==2 && full.rows(0)==8192 && full.start(1)==8192);
// A warm prompt-end mark retires with the last row, without a second tile.
constexpr ae::flash::detail::PrefixMark turn[]={{12371}};
constexpr PrefillTiles follow{12288,12371,4096,0,turn};
static_assert(follow.count()==1 && follow.rows(follow.begin)==83);

// Two 36-byte planes, ten-byte stripes split into six and four. After
// the second KV row there is room for one extra partial rotation.
constexpr ae::flash::detail::TailSpace tails{2,9,4,2,[](unsigned i){return i ? 4 : 6;}};
static_assert(tails.available(1)==6 && tails.offset(5,1)==6 && tails.offset(5,0)==42);
static_assert(tails.available(2)==5 && tails.offset(4,0)==10 && tails.offset(4,1)==48);
static_assert(tails.available(3)==4 && tails.available(7)==1 && tails.available(9)==0);
static_assert(ae::flash::detail::group_limit(10,8)==10);
static_assert(ae::flash::detail::group_limit(81920,8)==10688);

using ae::planner::Waves;
constexpr auto fits=[](unsigned cut) { return cut>=25 && cut<=36; };
constexpr auto dual=ae::planner::replica_cuts(48,{1,1},{2,1.5},fits);
static_assert(dual.cold==32 && dual.hot==36);
static_assert(!ae::planner::replica_cuts(48,{1,2},{2,1},fits).cold);
static_assert(!ae::planner::replica_cuts(48,{1,1},{4,2},fits).cold);
static_assert(Waves::for_goal(ae::Goal::decode,true).weight()==0);
static_assert(Waves::for_goal(ae::Goal::balanced,true).weight()==2);
static_assert(Waves::for_goal(ae::Goal::prefill,true).stage(2,1).serial_us==0);
static_assert(Waves::for_goal(ae::Goal::prefill,false).stage(2,1).serial_us==2);

static bool check_iq_policy() {
    using namespace ae;
    Host host{};
    host.devices={{4,80},{2,89},{1,70}};
    Limits limits;
    if (flash::iq_devices(host,limits)) return false;
    limits.gpus={2,4};
    if (!flash::iq_devices(host,limits)) return false;
    limits.gpus={2,1};
    if (!flash::iq_devices(host,limits)) return false;
    limits.gpus={1};
    if (flash::iq_devices(host,limits)) return false;
    limits.gpus={2,0};
    if (flash::iq_devices(host,limits)) return false;
    // Capability admission is deliberately not a claim of a resident plan
    // or RT acceleration. Generic Hopper and Blackwell SMs can use the same SM80+ path.
    for (int sm:{90,100,103,120,121}) {
        host.devices={{3,sm},{7,70},{8,61}};
        limits.gpus={3};
        if (!flash::iq_devices(host,limits)) return false;
        limits.gpus={3,7};
        if (!flash::iq_devices(host,limits)) return false;
        limits.gpus={3,8};
        if (flash::iq_devices(host,limits)) return false;
    }

    qwen::Plan p{};
    p.window=512;
    if (flash::iq_placement(p)) return false;
    p.flash_packed_experts=true;
    if (!flash::iq_placement(p)) return false;
    p.window=511;
    if (flash::iq_placement(p) || p.matmul!=MatmulMode::strict ||
        flash::Profile{}.matmul!=MatmulMode::strict) return false;
    // Only --matmul boost resolves this name. It is not a manual recipe.
    try { parse_matmul(matmul_name(MatmulMode::flash_iq)); }
    catch (const std::invalid_argument&) { return true; }
    return false;
}

static bool check_panel_plan() {
    using namespace ae;
    using flash::detail::retained_panels;
    Container part{};
    part.tensors={
        {"blk.0.attn_qkv.weight",{2560,10240},"Q6_K",0,21504000},
        {"blk.0.hc_attn_down.weight",{10240,320},"BF16",0,13107200},
        {"blk.0.ssm_out.weight",{6144,2560},"Q8_0",0,16711680},
        {"blk.3.indexer.k_proj.weight",{2560,128},"BF16",0,655360},
        {"blk.4.ssm_out.weight",{6144,2560},"Q8_0",0,16711680}
    };
    qwen::Plan p{};
    p.window=512;
    p.context=4096;
    p.codec_policy=CodecPolicy::phase;
    p.flash_prefill_split=4;
    p.mtp=2;
    p.flash_packed_experts=true;
    StageInfo front{0,0,5,0,512,true},tail{1,5,48,0,512,true};
    front.iq_prefill=true;
    // Layer four is mirrored for decode. Only the rear GPU needs its
    // prefill projection, in the representation used by that stage.
    auto views=retained_panels(part,p,front,256*MiB);
    if (views.size()!=2 || !views[0].q8_digits || views[1].layer!=3) return false;
    const auto award=views[0].bytes()+views[1].bytes();
    if (retained_panels(part,p,front,award).size()!=2 ||
        retained_panels(part,p,front,award-1).size()!=1) return false;
    views=retained_panels(part,p,tail,256*MiB);
    if (views.size()!=1 || views[0].layer!=4 || views[0].q8_digits) return false;
    p.context=2048;
    p.mtp=1;
    views=retained_panels(part,p,front,256*MiB);
    if (views.size()!=1 || views[0].q8_digits || views[0].bytes()!=60*MiB) return false;
    front.iq_prefill=false;
    return retained_panels(part,p,front,256*MiB).size()==3;
}

static bool check_costs() {
    using namespace ae::planner;
    auto cost=[](unsigned i,unsigned a,unsigned b)->std::optional<StageCost> {
        if (i==0 && b<=2) return b==1 ? StageCost{9,1} : StageCost{5,3};
        if (i==1 && b==3) return StageCost{1,1};
        if (i==2 && a==3) return StageCost{4,4};
        return {};
    };
    // First cut at 1 wins until the third device becomes the bottleneck.
    return partition(3,2,3,cost).ends==std::vector<unsigned>{1,3} &&
           partition(4,3,3,cost).ends==std::vector<unsigned>{2,3,4} &&
           partition(3,2,0,cost).us==6 && partition(4,2,3,cost).ends.empty();
}

// Tiny slot bank forces multiple passes. Repeated picks must still run
// once each and a hot expert at the end of the input must survive.
static bool check_slots(ae::CodecPolicy mode) {
    using namespace ae::flash;
    detail::ExpertSlots cache(2,mode);
    detail::Worklist list(16);
    std::array<unsigned,4> resident{};
    bool overlap=false;
    auto run=[&](std::span<const Pick> picks,unsigned expected) {
        unsigned reads=0,seen=0,busy=0;
        bool valid=true;
        cache.schedule(list,picks,1,[&](auto jobs,auto misses,bool retire) {
            valid&=misses.size()<=1;
            for (auto m:misses) {
                valid&=!(busy&(1u<<m.slot));
                overlap|=busy!=0 && !reads;
                resident[m.slot]=m.id;
                ++reads;
            }
            for (auto j:jobs) {
                valid&=!(seen&(1u<<j.pick));
                valid&=resident[j.slot]==picks[j.pick].expert;
                seen|=1u<<j.pick;
                busy|=1u<<j.slot;
            }
            if (retire) busy=0;
        });
        return valid && reads==expected && seen==(1u<<picks.size())-1;
    };
    const Pick seed[]={{10,1},{20,1}};
    const Pick work[]={{30,1},{40,1},{30,1},{50,1},{60,1},{20,1},{10,1}};
    if (!run(seed,2) || !run(work,4)) return false;
    cache.resize(3);
    const Pick extra[]={{70,1}};
    if (!run(extra,1) || !run(extra,0)) return false;
    cache.resize(2);
    if (!run(extra,1)) return false;

    // The hot hit (70) and hot miss (80) must both survive a 7-expert
    // window, even though the four-slot bank turns over mid-request.
    cache.resize(4);
    const Pick burst[]={{70,1},{70,1},{70,1},{80,1},{80,1},{80,1},
                        {101,1},{102,1},{103,1},{104,1},{105,1}};
    const Pick hot[]={{70,1},{80,1}};
    if (!run(burst,6) || !run(hot,0)) return false;

    // Fill every slot, then recycle two under the retained hot hits.
    const Pick full[]={{70,1},{80,1},{20,1},{30,1}};
    const Pick next[]={{70,1},{80,1},{70,1},{80,1},{20,1},{30,1},
                       {40,1},{50,1},{60,1},{90,1}};
    if (!run(full,2)) return false;
    overlap=false;
    if (!run(next,4) || !overlap || !run(hot,0)) return false;
    if (mode==ae::CodecPolicy::baseline) return true;

    // Four hot hits, one cold miss. The two-stripe reserve should only
    // displace the least requested hit, regardless of physical slot order.
    cache.resize(0);
    cache.resize(4);
    const Pick prime[]={{1,1},{2,1},{3,1},{4,1}};
    const Pick five[]={{1,1},{1,1},{2,1},{2,1},{3,1},{3,1},{4,1},{4,1},{4,1},{5,1}};
    if (!run(prime,4) || !run(five,1)) return false;
    return cache.lookup(1)<0 && cache.lookup(4)>=0 && cache.lookup(5)>=0;
}

// Two CPU picks, six hits and two uploads fill an eight-slot device bank.
// Fail the first transfer of a split pass, then retry as one stripe.
static bool check_decode_retry(ae::CodecPolicy mode) {
    using namespace ae::flash;
    detail::ExpertSlots slots(active-2,mode);
    detail::Worklist work(active);
    std::array<Pick,active> row;
    std::array<bool,experts> bypass{};
    for (unsigned i=0;i<active;++i) row[i]={i,1};
    bypass[active-2]=bypass[active-1]=true;
    std::array<unsigned,active-2> device{};
    auto upload=[&](auto misses) { for (auto m:misses) device[m.slot]=m.id; };
    slots.schedule(work,row,active,[&](auto,auto misses,bool){upload(misses);},bypass.data());
    row[0].expert=active;
    row[1].expert=active+1;
    struct ShortRead {};
    try {
        slots.schedule(work,row,1,[](auto,auto misses,bool) {
            if (!misses.empty()) throw ShortRead{};
        },bypass.data());
        return false;
    } catch (ShortRead) {}
    if (slots.lookup(active)>=0 || slots.lookup(active+1)>=0) return false;

    unsigned calls=0,reads=0;
    bool valid=true;
    std::array<unsigned,active> seen{};
    slots.schedule(work,row,2,[&](auto jobs,auto misses,bool) {
        ++calls;
        reads+=unsigned(misses.size());
        upload(misses);
        for (auto j:jobs) {
            valid&=device[j.slot]==row[j.pick].expert;
            ++seen[j.pick];
        }
    },bypass.data());
    for (unsigned i=0;i<active;++i) if (seen[i]!=unsigned(!bypass[row[i].expert])) return false;
    const bool joined=mode==ae::CodecPolicy::phase && ae::planner::ExpertRates::automatic();
    return valid && calls==(joined ? 1u : 2u) && reads==2;
}

static bool check_host_split() {
    using namespace ae::flash;
    using namespace ae::planner;
    // One 1 MB expert and a 10 KB activation per visit. Three misses
    // can cover a 200 us job on the slow link, none on the fast link.
    constexpr ExpertShape shape{4,1'000'000,10'000,6'000,true};
    ExpertQuote slow(shape,{5}),fast(shape,{25});
    slow.begin(0,2);
    if (slow.take(1)) return false;
    slow.observe(false);
    slow.begin(3,2);
    fast.begin(3,2);
    if (!slow.take(2) || slow.take(1) || fast.take(2) ||
        slow.cost().bytes!=12'000 || slow.cost().transfer!=2'020'000) return false;
    detail::ExpertSlots slots(6,ae::CodecPolicy::phase);
    const Pick picks[]={{1,1},{2,1},{3,1},{1,1},{4,1},{5,1},{6,1},{7,1},
                        {8,1},{9,1},{10,1},{11,1},{12,1},{13,1},{13,1}};
    std::array<unsigned,experts> cold{};
    for (auto p:picks) ++cold[p.expert];
    std::array<bool,experts> bypass{};
    ExpertQuote balance(shape);
    balance.calibrate(5);
    if (balance.enabled()!=ExpertRates::automatic()) return false;
    balance.calibrate(0);
    if (balance.enabled()) return false;
    // With equal pair costs spend the three available rows on ordinary
    // RAM first. Expert 1 can use DMA without any staging copy.
    const auto n=ae::codec::assign_host(cold,balance,3,8,
        [](unsigned id){return std::pair{id==1 || id==4 || id==13,id==1};},
        [&](unsigned id,bool,unsigned,unsigned){bypass[id]=true;});
    if (n!=3 || !bypass[4] || bypass[1] || !bypass[13]) return false;
    detail::Worklist list{unsigned(std::size(picks))};
    std::array<unsigned,std::size(picks)> gpu{};
    slots.schedule(list,picks,slots.stripe_width(16),[&](auto jobs,auto,bool) {
        for (auto j:jobs) ++gpu[j.pick];
    },bypass.data());
    for (unsigned i=0;i<gpu.size();++i)
        if (gpu[i]!=unsigned(!bypass[picks[i].expert])) return false;
    return slots.lookup(13)<0 && slots.lookup(4)<0;
}

static bool check_cpu_int8_policy() {
    using namespace ae;
    using namespace ae::flash;
    using namespace ae::flash::detail;
    if (qwen::Request{}.cpu_int8 || qwen::Plan{}.cpu_int8) return false;
    qwen::Plan strict{};
    strict.window=16;
    strict.context=128;
    strict.prefix_cache=true;
    auto packed=strict;
    packed.cpu_int8=true;
    if (!reusable_layout(strict,strict,16) || !reusable_layout(packed,packed,16) ||
        reusable_layout(strict,packed,16) || reusable_layout(packed,strict,16)) return false;
    packed.window=8;
    auto wide=packed;
    wide.window=16;
    if (!reusable_layout(wide,packed,16)) return false;
    // Use the public lazy SDK before opening model files. Conflicting
    // devices must be rejected even if the model catalog is not available.
    Host host{};
    host.cores=4;
    Limits limits;
    limits.gpus={0};
    Model model{};
    qwen::Request request;
    request.cpu_int8=true;
    request.plan_only=true;
    auto rejects=[&](const Limits& budget,const char* reason) {
        try { Runtime(model,host,budget).run(request); }
        catch (const std::invalid_argument& e) {
            return std::string_view(e.what()).find(reason)!=std::string_view::npos;
        }
        return false;
    };
    if (!rejects(limits,"CPU-only")) return false;
    limits.gpus.clear();
    return int8_supported() || rejects(limits,"AVX2");
}

static bool check_cpu_int8_ffn() {
    using namespace ae;
    using namespace ae::flash;
    using namespace ae::flash::detail;
    if (!int8_supported()) return true; // Portable baseline still uses FP32.
    // A compact synthetic file exercises the real grouped reader, mixed
    // codecs, gate/up/down and shared/routed jobs. Zero router scores select
    // IDs 0..9 deterministically; no other expert is needed by this fixture.
    // The in-memory catalog describes full bank geometry, but physically
    // stores just these slices. It is not a loadable whole model.
    const auto path=std::filesystem::temp_directory_path()/
        ("ae-flash-int8-ffn-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup(){std::error_code ec;std::filesystem::remove(path,ec);}
    } cleanup{path};
    Model model{};
    auto& part=model.parts.emplace_back();
    part.path=path;
    part.meta={{"general.architecture","qwen4exp"},{"qwen4exp.expert_used_count","10"}};
    const std::uint64_t router_bytes=2ull*width*experts, gain_bytes=2ull*width;
    const std::uint64_t slice_bytes=std::uint64_t(width)*hidden/32*34;
    const std::uint64_t bank_offset=router_bytes+gain_bytes;
    const std::uint64_t shared_bf16=bank_offset+active*slice_bytes;
    {
        std::ofstream out(path,std::ios::binary);
        std::vector<Byte> zeros(bank_offset);
        out.write(reinterpret_cast<const char*>(zeros.data()),zeros.size());
        std::vector<Byte> data(slice_bytes);
        for (std::size_t i=0;i<data.size();i+=34) {
            data[i]=0;
            data[i+1]=0x24; // fp16 0.015625
            for (unsigned j=0;j<32;++j) data[i+2+j]=Byte(int(j%15)-7);
        }
        for (unsigned i=0;i<active;++i)
            out.write(reinterpret_cast<const char*>(data.data()),data.size());
        // One shared expert projection falls back to its BF16 path.
        std::vector<std::uint16_t> bf(std::uint64_t(width)*hidden,0x3d80);
        out.write(reinterpret_cast<const char*>(bf.data()),bf.size()*sizeof(bf[0]));
        if (!out) return false;
    }
    const std::string p="blk.0.ffn_";
    part.tensors={
        {p+"gate_inp.weight",{width,experts},"BF16",0,router_bytes},
        {p+"gate_inp_shexp.weight",{width},"BF16",router_bytes,gain_bytes},
        {p+"gate_exps.weight",{width,hidden,experts},"Q8_0",bank_offset,slice_bytes*experts},
        {p+"up_exps.weight",{width,hidden,experts},"Q8_0",bank_offset,slice_bytes*experts},
        {p+"down_exps.weight",{hidden,width,experts},"Q8_0",bank_offset,slice_bytes*experts},
        {p+"gate_shexp.weight",{width,hidden},"Q8_0",bank_offset,slice_bytes},
        {p+"up_shexp.weight",{width,hidden},"BF16",shared_bf16,2ull*width*hidden},
        {p+"down_shexp.weight",{hidden,width},"Q8_0",bank_offset,slice_bytes}
    };
    Floats input(3*width);
    for (unsigned i=0;i<input.size();++i)
        input[i]=.01f*(int(i%29)-14)+.02f*std::sin(float(i));
    Workers one(1),three(3);
    const auto strict=ExpertGroup(model,one).run(0,input);
    const auto packed=ExpertGroup(model,one,true).run(0,input);
    const auto parallel=ExpertGroup(model,three,true).run(0,input);
    if (strict.picks.size()!=packed.picks.size() || strict.output.size()!=packed.output.size() ||
        packed.output!=parallel.output || strict.output==packed.output ||
        packed.unique_experts!=active || packed.router_bytes!=strict.router_bytes) return false;
    for (unsigned i=0;i<strict.picks.size();++i)
        if (strict.picks[i].expert!=packed.picks[i].expert ||
            strict.picks[i].weight!=packed.picks[i].weight ||
            packed.picks[i].expert!=parallel.picks[i].expert ||
            packed.picks[i].weight!=parallel.picks[i].weight) return false;
    double error=0,norm=0;
    for (unsigned i=0;i<strict.output.size();++i) {
        const double v=strict.output[i],d=double(packed.output[i])-v;
        error+=d*d;
        norm+=v*v;
    }
    if (!(norm>0 && error<.01*norm)) {
        std::cerr<<"Synthetic FFN relative L2 "<<std::sqrt(error/norm)<<"\n";
        return false;
    }
    return true;
}

static bool check_host_index_scores() {
    using namespace ae::flash::detail;
    constexpr unsigned heads=4, dim=128, keep=512;
    const auto order=[](IndexCandidate a,IndexCandidate b) {
        return a.score==b.score ? a.group<b.group : a.score>b.score;
    };
    std::mt19937 rng(942);
    const auto draw=[&] { return float(int(rng()%16385)-8192)/3173.f; };
    for (const unsigned groups:{0u,1u,513u,1025u,2049u}) {
        // Deliberately leave both input pointers off a vector boundary.
        std::vector<float> q(heads*dim+1), keys(groups*dim+1);
        for (auto& x:q) x=draw();
        for (auto& x:keys) x=draw();
        if (groups>3) {
            // Exact ties: one copied key and two zero-score clamps.
            std::copy_n(keys.data()+1,dim,keys.data()+1+dim);
            std::fill_n(keys.data()+1+2*dim,2*dim,0.f);
        }
        for (unsigned trial=0;trial<6;++trial) {
            if (trial==1) for (auto& x:q) x=std::ldexp(x,-20);
            if (trial==2) std::fill(q.begin(),q.end(),-0.f);
            if (trial==3) for (auto& x:q) x=std::ldexp(draw(),-126);
            if (trial==4) for (auto& x:q) x=std::ldexp(draw(),90);
            if (trial==5) q[1]=std::numeric_limits<float>::quiet_NaN();
            std::vector<IndexCandidate> actual(groups+1,{-1.f,~0u}), expected(groups);
            for (unsigned g=0;g<groups;++g) {
                // Old scalar arithmetic independently expressed per head.
                float score=0;
                for (unsigned h=0;h<heads;++h) {
                    float lane[16]{};
                    for (unsigned k=0;k<dim;++k)
                        lane[k%16]+=q[1+h*dim+k]*keys[1+g*dim+k];
                    for (unsigned step=8;step;step/=2)
                        for (unsigned j=0;j<step;++j) lane[j]+=lane[j+step];
                    score+=std::max(0.f,lane[0])/std::sqrt(float(dim));
                }
                expected[g]={score,g};
            }
            for (const auto score:{index_scores_scalar,index_scores}) {
                score(q.data()+1,keys.data()+1,groups,actual.data());
                if (actual.back().score!=-1.f || actual.back().group!=~0u) return false;
                for (unsigned g=0;g<groups;++g)
                    if (actual[g].group!=g || std::bit_cast<std::uint32_t>(actual[g].score)!=
                        std::bit_cast<std::uint32_t>(expected[g].score)) return false;
            }
            if (groups>keep) {
                std::nth_element(actual.begin(),actual.begin()+keep,actual.begin()+groups,order);
                std::sort(expected.begin(),expected.end(),order);
                std::vector<unsigned> ids, reference;
                for (unsigned i=0;i<keep;++i) {
                    ids.push_back(actual[i].group);
                    reference.push_back(expected[i].group);
                }
                std::sort(ids.begin(),ids.end());
                std::sort(reference.begin(),reference.end());
                if (ids!=reference) return false;
            }
        }
    }
    return true;
}

int main() {
    if (!check_host_index_scores()) {
        std::cerr<<"Flash CPU sparse index score mismatch\n";
        return 1;
    }
    if (!check_cpu_int8_policy() || !check_cpu_int8_ffn()) {
        std::cerr<<"Flash CPU INT8 integration mismatch\n";
        return 1;
    }
    if (!check_iq_policy()) {
        std::cerr<<"Flash IQ precision policy mismatch\n";
        return 1;
    }
    if (!check_panel_plan()) {
        std::cerr<<"Flash retained panel plan mismatch\n";
        return 1;
    }
    if (!check_costs()) {
        std::cerr<<"pipeline cost partition mismatch\n";
        return 1;
    }
    if (!check_slots(ae::CodecPolicy::baseline) || !check_slots(ae::CodecPolicy::joint) ||
        !check_decode_retry(ae::CodecPolicy::observe) || !check_decode_retry(ae::CodecPolicy::phase) ||
        !check_host_split()) {
        std::cerr<<"Flash expert slot schedule mismatch\n";
        return 1;
    }
    using namespace ae::flash::quant;
    // FNV-1a over the little-endian float rows produced by llama.cpp b12977
    // ggml_get_type_traits(type)->to_float for these deterministic blocks.
    const std::map<std::string_view,std::uint32_t> expected{
        {"IQ2_S",0x80697abd}, {"IQ3_S",0xddd84288}, {"IQ3_XXS",0xd9ed9456},
        {"IQ4_XS",0x460e5c0b}, {"IQ4_NL",0x1246dad8}, {"Q2_0",0xef556c38},
        {"Q4_K",0x6f5f32b0}, {"Q5_K",0xea9eb7f8}, {"Q6_K",0x90dbd119}, {"Q8_0",0x001d3989}
    };
    for (const Codec& c: codecs) {
        Byte block[4*210];
        for (unsigned i=0; i<c.bytes; ++i) block[i]=Byte(i*109+i*i*12+29);
        const int d=c.name=="Q6_K" ? 208 : 0;
        block[d]=0; block[d+1]=0x38;
        if (c.name=="Q4_K" || c.name=="Q5_K") { block[2]=0; block[3]=0x34; }
        if (c.name=="Q2_0") { block[18]=0; block[19]=0xb4; }
        float decoded[4*256];
        c.decode(block,decoded);
        std::uint32_t hash=2166136261u;
        for (unsigned i=0; i<c.width; ++i) {
            const auto bits=std::bit_cast<std::uint32_t>(decoded[i]);
            for (unsigned shift=0; shift<32; shift+=8)
                hash=(hash^Byte(bits>>shift))*16777619u;
        }
        // Four blocks let a pair exercise both wide Gate/Up and short Down
        // decoders with the same eight-block input buffer.
        for (unsigned i=1;i<4;++i) {
            std::copy_n(block,c.bytes,block+i*c.bytes);
            std::copy_n(decoded,c.width,decoded+i*c.width);
        }
        float x[8*256],y[8];
        for (unsigned i=0;i<8*c.width;++i) x[i]=float(int((i*i+3*i+5)%101)-50)/32;
        for (unsigned rows:{1,2,3,4,7,8}) {
            const auto cols=rows==2 ? 4*c.width : c.width;
            ae::flash::detail::Projection{c,cols,1,block}.rows(0,1,rows,x,y);
            for (unsigned i=0;i<rows;++i)
                if (y[i]!=ae::flash::detail::dot(decoded,x+i*cols,cols)) {
                    std::cerr<<c.name<<" differs after dispatch\n";
                    return 1;
                }
        }
        if (hash!=expected.at(c.name)) {
            std::cerr<<c.name<<" differs from the reference\n";
            return 1;
        }
    }
    // Q2_0 is used by the low-bit Down bank. Exercise different packed
    // bytes, scales and output channels at real Down/Gate widths, including
    // a misaligned source and a partial output-channel tile.
    const auto& q2=*std::find_if(std::begin(codecs),std::end(codecs),
        [](const Codec& c){return c.name=="Q2_0";});
    constexpr std::uint16_t scales[]={0,0x8000,1,0x8001,0x03ff,0x83ff,0x3800,0xb400,0x7bff,0xfbff};
    for (unsigned cols:{640u,2560u}) {
        constexpr unsigned out=5;
        const size_t stride=cols/q2.width*q2.bytes;
        std::vector<Byte> storage(out*stride+1);
        auto* packed=storage.data()+1;
        for (size_t block=0;block<out*stride/18;++block) {
            auto* p=packed+18*block;
            const auto s=scales[block%std::size(scales)];
            p[0]=Byte(s); p[1]=Byte(s>>8);
            for (unsigned i=0;i<16;++i) p[2+i]=Byte(block*19+i*23);
        }
        for (unsigned rows:{1u,2u,3u,4u,7u,8u,16u}) {
            std::vector<float> x(rows*cols), y(rows*out,-123.f), w(cols);
            for (size_t i=0;i<x.size();++i) x[i]=float(int((i*29+i/13)%127)-63)/16;
            const ae::flash::detail::Projection projection{q2,cols,out,packed};
            projection.rows(1,out-1,rows,x.data(),y.data());
            for (unsigned j=1;j<out-1;++j) {
                // Independent packed-byte expansion; no shared Q2 decoder.
                for (unsigned k=0;k<cols;k+=64) {
                    const auto* p=packed+j*stride+(k/64)*18;
                    const float d=scale(p);
                    for (unsigned i=0;i<64;++i)
                        w[k+i]=d*(int((p[2+i/4]>>(2*(i%4)))&3)-1);
                }
                for (unsigned row=0;row<rows;++row) {
                    const auto ref=ae::flash::detail::dot(x.data()+row*cols,w.data(),cols);
                    if (std::bit_cast<std::uint32_t>(y[row*out+j])!=std::bit_cast<std::uint32_t>(ref)) {
                        std::cerr<<"Q2_0 tiled projection differs after dispatch\n";
                        return 1;
                    }
                }
            }
            for (unsigned row=0;row<rows;++row)
                if (y[row*out]!=-123.f || y[row*out+out-1]!=-123.f) {
                    std::cerr<<"Q2_0 partial projection wrote outside its channel tile\n";
                    return 1;
                }
        }
    }
}
