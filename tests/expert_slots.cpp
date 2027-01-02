#include "core/expert_cache.hpp"
#include "execution/expert_slots.hpp"
#include "execution/qwen_plan.hpp"
#include "execution/sweep_space.hpp"
#include "codec/kv.hpp"
#include "codec/expert_balance.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <iostream>
#include <stdexcept>

template<int resident,int preload=0>
void check_slots() {
    using namespace ae::qwen;
    constexpr int loan=19, slots=256+8*(blocks-resident)+loan;
    ExpertSlots directory(slots,resident,preload!=0,preload);
    std::array<ae::cuda::Routes,32> rows{};
    for (int i=0;i<256;++i) rows[i/8].ids[i%8]=i;
    int map[256],missing[256];
    auto bind=[&](int layer,std::span<const ae::cuda::Routes> batch) {
        return directory.bind(layer,batch,map,missing,{});
    };
    directory.begin_sweep(loan);
    for (int layer=resident;layer<blocks;++layer) {
        directory.enter(layer);
        const int expected=layer<resident+preload ? 0 : 256;
        if (bind(layer,rows)!=expected) throw std::runtime_error("wrong initial expert set");
        std::array<bool,slots> used{};
        for (int slot:map) {
            if (unsigned(slot)>=slots-loan || used[slot])
                throw std::runtime_error("active expert collided with another expert or a residual");
            used[slot]=true;
        }
        if (bind(layer,rows)!=0) throw std::runtime_error("second window refetched the same experts");
        if constexpr (preload) {
            // Repeated tail routes should survive a one-off final row.
            for (int k=0;k<12;++k) bind(layer,std::span(rows).last(1));
            bind(layer,std::span(rows).first(1));
        }
        directory.leave(layer);
    }
    directory.end_sweep(loan);
    if (preload && directory.slot(resident,42)>=0)
        throw std::runtime_error("preloaded layer still owns cold slots");

    // A cancelled sweep exits with one layer open. All depths must remain
    // reachable, including the eight retained experts of every prior layer.
    directory.begin_sweep(loan);
    directory.enter(resident);
    directory.leave(resident);
    directory.enter(resident+1);
    directory.end_sweep(loan);
    for (int layer=resident;layer<blocks;++layer)
        if (bind(layer,std::span(rows).last(1))!=0)
            throw std::runtime_error("lost a hot expert during the handoff");

    // Empty loaned slots become the next eviction candidates.
    bind(resident,rows);
    std::array<bool,slots> used{};
    for (int slot:map) {
        if (unsigned(slot)>=slots || used[slot]) throw std::runtime_error("decode lost an active expert");
        used[slot]=true;
    }
    for (int i=slots-loan;i<slots;++i)
        if (!used[i]) throw std::runtime_error("activation storage was not returned to the cache");
}

void rolling_upload(bool elastic) {
    using namespace ae::qwen;
    constexpr int loan=17, available=512+5*blocks;
    ExpertSlots slots(available+loan,0,elastic,2);
    std::array<int,256> previous{},current{},missing{};
    ae::cuda::Routes last{};
    for (int pass=0;pass<2;++pass) {
        slots.begin_sweep(loan,true);
        for (int i=0;i<blocks;++i) {
            slots.fill(i,current.data(),missing.data());
            std::array<bool,available> taken{};
            for (int e=0;e<256;++e) {
                const int id=current[e];
                if (unsigned(id)>=available || slots.slot(i,e)!=id || taken[id])
                    throw std::runtime_error("prefetch crossed the sweep boundary");
                taken[id]=true;
                if (i && slots.slot(i-1,e)!=previous[e])
                    throw std::runtime_error("prefetch overwrote a live layer");
            }
            if (i) slots.finish(i-1,{&last,1});
            previous=current;
        }
        slots.finish(blocks-1,{&last,1});
        slots.end_sweep(loan);
    }
}

static void incremental() {
    using namespace ae::qwen;
    constexpr int capacity=256+32;
    ExpertSlots slots(capacity,37,true);
    slots.seed(0,39,16);
    std::array<ae::cuda::Routes,64> rows{};
    int map[256],missing[256];
    // Return parked slots from a cancelled ordinary sweep first.
    slots.begin_sweep(0);
    slots.end_sweep(0);
    slots.begin_sweep(0,false,true);
    for (int layer=37;layer<40;++layer) {
        slots.enter(layer);
        for (int i=0;i<256;++i) {
            rows[i/8].ids[i%8]=i;
            rows[32+i/8].ids[i%8]=layer==37 ? i%16 : i;
        }
        const int n=slots.bind(layer,rows,map,missing,{});
        if (n!=(layer==39 ? 240 : 256)) throw std::runtime_error("premature eviction of a future layer");
        std::array<bool,capacity> live{};
        for (int slot:map) {
            if (unsigned(slot)>=capacity || live[slot]) throw std::runtime_error("incremental slot conflict");
            live[slot]=true;
        }
        slots.leave(layer);
    }
    slots.end_sweep(0);
    // The first layer's sixteen recurring experts exceed an equal share
    // of the 32 spare slots. All should survive the two dense scans.
    slots.begin_sweep(0,false,true);
    slots.enter(37);
    const auto tail=std::span(rows).first(2);
    if (slots.bind(37,tail,map,missing,{}))
        throw std::runtime_error("lost frequent experts across windows");

    slots.end_sweep(0);
    slots.begin_sweep(0);
    slots.enter(37);
    if (slots.bind(37,tail,map,missing,{}))
        throw std::runtime_error("lost residents after a sweep change");
    slots.end_sweep(0);
}

// A GPU phase can replace every slot without touching the CPU LRU.
static void rotated_panels() {
    using namespace ae::qwen;
    ExpertSlots slots(528,36,true,0,40,true);
    slots.seed(0,36,8);
    slots.seed(8,37,8);
    slots.seed(16,38,256);
    slots.seed(272,39,256);
    slots.discard_tail(512);
    if (slots.slot(38,0)!=-1 || slots.slot(39,255)!=-1)
        throw std::runtime_error("retired panel still visible");

    ae::cuda::Q6Promotions batch{};
    ae::cuda::Routes row{};
    for (int j=0;j<8;++j) row.ids[j]=j+4;
    if (slots.retain(36,{&row,1},batch)!=4) throw std::runtime_error("wrong promotion count");
    for (int i=0;i<4;++i) {
        auto [id,slot]=batch.moves[i];
        if (id<8 || id>=12 || unsigned(slot)>=4 || slots.slot(36,id)!=slot ||
            slots.slot(36,i)!=-1 || slots.slot(36,i+4)!=i+4 || slots.slot(37,i)!=8+i)
            throw std::runtime_error("promotion crossed a live expert");
    }
    if (slots.retain(36,{&row,1},batch)) throw std::runtime_error("resident expert moved twice");
}

static void phase_change() {
    using ae::codec::PullMap;
    using ae::qwen::blocks;
    using ae::qwen::ExpertSlots;
    constexpr int n=512, begin=blocks-3;
    ExpertSlots slots(n,begin,true,2);
    std::vector<uint64_t> storage((PullMap::bytes(blocks*256,n)+7)/8);
    PullMap map(storage.data(),blocks*256);
    slots.export_rows(map);
    const int incoming=(blocks-1)*256+7;
    const int old=map.keys[9];
    map.entries[old].slot=-1;
    map.entries[incoming]={9,3,1,3};
    map.keys[9]=incoming;
    map.state->rows=3;
    slots.import_rows(map);
    if (slots.slot(begin,9)!=-1 || slots.slot(blocks-1,7)!=9)
        throw std::runtime_error("stale slot after returning from device lookup");
    slots.export_rows(map);
    if (map.entries[incoming].last || map.entries[old].slot!=-1 || map.keys[9]!=incoming)
        throw std::runtime_error("incorrect age or directory on re-entry");
    // A one-tile follow-up leaves only the surviving KV slots intact.
    const int first=begin*256;
    constexpr int tags[]{-2,0,15,16,23,24};
    std::copy_n(tags,std::size(tags),map.shadow+first);
    slots.export_rows(map,16,24);
    constexpr int kept[]{-1,-1,-1,16,23,-1};
    if (!std::equal(std::begin(kept),std::end(kept),map.shadow+first))
        throw std::runtime_error("workspace or overwritten KV slot survived the turn");
}

void exchange_batch() {
    using namespace ae::codec;
    PullMap::State s{};
    std::array<int,128> inverse{},tags{};
    inverse.fill(-1);
    tags.fill(-1);
    s.limit=40;
    auto bind=[&](int start,int old) {
        for (int i=0;i<24;++i) {
            s.pending[i]=start+i;
            s.exchange[i]=old+i;
        }
        const auto hits=exchanges(s,inverse.data(),tags.data(),0,24);
        for (int i=0;i<24;++i) {
            const int x=s.exchange[i];
            if (tags[x>=0?x:~x]!=old+i) throw std::runtime_error("loan collision in verification");
        }
        return hits;
    };
    if (bind(0,24) || bind(24,48)!=24) throw std::runtime_error("loan round trip");
    // Revoke the upper slots without clearing their inverse mappings.
    s.limit=24;
    s.hand=37;
    if (bind(72,0) || bind(48,24)) throw std::runtime_error("stale loan after overwrite");
}

static void exchange_windows() {
    using namespace ae::codec;
    constexpr int base=3*256, peer=256, capacity=40, reduced=24;
    static_assert(reduced>=PullMap::routes*PullMap::max_rows);
    PullMap::State s{};
    s.limit=capacity;
    s.hand=capacity-1;
    std::array<int,base+256> inverse{};
    std::array<int,capacity> tags{};
    inverse.fill(-1);
    tags.fill(-1);
    auto seed=[&](int slot,int key) {
        tags[slot]=key;
        inverse[key]=slot;
    };
    seed(39,base+3);
    seed(0,base+5);
    seed(1,peer+5);
    seed(22,base+6);
    seed(23,base+7);
    seed(24,base+8);
    seed(25,base+9);
    seed(38,peer+3);
    seed(2,base+10);

    auto window=[&](int layer,std::initializer_list<int> pending,
                    std::initializer_list<int> old,unsigned expected_hits) {
        std::copy(pending.begin(),pending.end(),s.pending);
        std::copy(old.begin(),old.end(),s.exchange);
        const auto before=tags; // Physical contents before any copy blocks run.
        auto after=before;
        auto expected_inverse=inverse;
        auto hand=s.hand;
        std::array<bool,capacity> reserved{};
        const auto hits=exchanges(s,inverse.data(),tags.data(),layer,int(pending.size()));
        unsigned reference_hits=0;
        for (size_t i=0;i<pending.size();++i) {
            const int id=pending.begin()[i], victim=old.begin()[i], x=s.exchange[i];
            if (s.pending[i]!=id) throw std::runtime_error("exchange modified pending route");
            if (id<0) {
                if (x!=victim) throw std::runtime_error("skipped exchange was modified");
                continue;
            }
            // Search actual old contents, not the (possibly stale) inverse
            // directory. Already reserved positions cannot satisfy later reads.
            const auto found=std::find(before.begin(),before.begin()+s.limit,layer+id);
            int slot=int(found-before.begin());
            const bool hit=slot<s.limit && !reserved[slot];
            if (!hit) {
                const int start=hand<s.limit?hand:0;
                for (int d=0;d<s.limit;++d) {
                    slot=(start+d)%s.limit;
                    if (!reserved[slot]) break;
                }
                hand=slot+1;
            }
            if (x!=(hit?slot:~slot) || reserved[slot])
                throw std::runtime_error("wrong exchange hit or ring slot");
            reserved[slot]=true;
            after[slot]=victim;
            if (victim>=0) expected_inverse[victim]=slot;
            reference_hits+=hit;
        }
        if (hits!=reference_hits || hits!=expected_hits || tags!=after ||
            inverse!=expected_inverse || s.hand!=hand)
            throw std::runtime_error("exchange directory or hit count diverged");
        for (int i=0;i<s.limit;++i)
            if (tags[i]>=0 && inverse[tags[i]]!=i)
                throw std::runtime_error("live tag lost its inverse");
    };

    // Last slot is a hit. A miss wraps past it and claims slot zero,
    // displacing a later requested hit. Primary hits and CPU bypasses
    // contribute neither copies nor swaps.
    window(base,{3,4,5,6,-1,-2-12,7,13},
                {peer+20,peer+21,peer+22,-1,17,18,peer+23,peer+24},3);

    // Revoking loans leaves the shadow and upper tags intact, but a
    // request must not read them until they are available again.
    s.limit=reduced;
    window(peer,{21,20,-1,3,22,14,15,16},
                {base+30,base+31,19,base+32,base+33,base+34,-1,base+35},2);

    // The pool growth protocol invalidates just the returning tags,
    // retaining stale shadow addresses and every still-valid lower slot.
    std::fill(tags.begin()+reduced,tags.end(),-1);
    s.limit=capacity;
    window(base,{30,8,9,-1,33,34,35,36},
                {peer+40,peer+41,peer+42,20,peer+43,peer+44,peer+45,peer+46},4);

    // A primary victim can be needed by a later row. Its newly assigned
    // tag is not yet physically present in the secondary bank.
    window(peer,{60,40,-1,-1,-1,-1,-1,-1,70,-1,-1,-1,-1,-1,-1,-1},
                {peer+70,base+60,1,2,3,4,5,6,base+61,7,8,9,10,11,12,13},1);
}

void kv_fit() {
    using namespace ae::qwen;
    using ae::KvStorage,ae::MiB;
    constexpr auto guarded=KvStorage::prefix8;
    static_assert(ae::kv_extent(guarded,0)==0 && ae::kv_extent(guarded,2048)==2048*512);
    static_assert(ae::kv_extent(guarded,2049)==2048*512+144);
    static_assert(ae::kv_extent(guarded,32768)*sizeof(float)==20*MiB+896*1024);
    // At 64K each FP16 layer saves 128 MiB. INT8 saves another 56 MiB.
    constexpr auto first=fit_kv(10,65536,128*MiB+1,true);
    static_assert(first.half==2 && !first.i8 && first.storage(10,7)==KvStorage::f32);
    static_assert(first.storage(10,8)==KvStorage::f16 && first.words_before(10,10)==8*512+2*256);
    constexpr auto mixed=fit_kv(10,65536,1336*MiB+1,true);
    static_assert(mixed.half==8 && mixed.i8==2 && mixed.storage(10,7)==KvStorage::f16);
    static_assert(mixed.storage(10,8)==KvStorage::i8 && mixed.words_before(10,9)==8*256+144);
    static_assert(fit_kv(10,65536,1840*MiB,true).i8==10);
    static_assert(fit_kv(10,65536,1840*MiB+1,true).words_before(10,10)==10*512);
    static_assert(fit_kv(10,65536,1280*MiB+1,false).words_before(10,10)==10*512);
    constexpr auto streaming=residency_kv(KvFormat::adaptive,10,65536,1840*MiB+1,true);
    static_assert(streaming.storage(10,0)==guarded && streaming.storage(10,9)==guarded);
    static_assert(!residency_kv(KvFormat::fit_i8,10,65536,1840*MiB+1,true).i8);

    // The planner must buy residency with real page-aligned banks. Compare
    // its risk to the shortest INT8 suffix without fixing any layer choice.
    Request req;
    req.context=65535;
    const Context base(req,{});
    const auto capacity=Context::physical_capacity(req);
    if (capacity!=65536 || base.physical!=capacity) throw std::runtime_error("unaligned KV capacity");
    bool improved=false;
    for (uint64_t gap:{128*MiB+1,1024*MiB,1280*MiB+1,1840*MiB,1840*MiB+1}) {
        const auto choice=residency_kv(KvFormat::adaptive,10,capacity,gap);
        const auto reference=residency_kv(KvFormat::fit_i8,10,capacity,gap);
        const Context compact(req,{},choice);
        if (gap>1840*MiB) {
            if (compact.bytes!=base.bytes) throw std::runtime_error("compressed a streaming layout");
            continue;
        }
        const auto risk=ae::planner::kv_risk(10,choice.half,choice.i8);
        const auto prior=ae::planner::kv_risk(10,reference.half,reference.i8);
        if (compact.bytes+gap>base.bytes || risk>prior)
            throw std::runtime_error("adaptive KV missed capacity or exceeded fit-i8 risk");
        improved|=risk<prior;
        for (unsigned i=0;i<10;++i)
            if (compact.kv_offset(i+1)!=compact.kv_offset(i)+2*compact.kv_bank_words(i))
                throw std::runtime_error("noncontiguous mixed KV banks");
    }
    if (!improved) throw std::runtime_error("adaptive KV never improved on fit-i8");
    const auto protected_tail=residency_kv(KvFormat::adaptive,10,capacity,1024*MiB);
    if (!protected_tail.prefix || !protected_tail.half || !protected_tail.i8 ||
        protected_tail.storage(10,9)!=ae::KvStorage::prefix8)
        throw std::runtime_error("unused capacity in a mixed bank did not protect its prefix");
}

void expert_capacity() {
    using namespace ae::qwen;
    Plan plan{};
    Layout mem;
    mem.segment={0,12};
    mem.resident=12;
    plan.stages.emplace_back();
    account_experts(plan,mem);
    mem.segment={12,40};
    mem.resident=14;
    mem.slots=259;
    mem.gate_slots=3;
    mem.work_slots=64;
    plan.stages.emplace_back();
    account_experts(plan,mem);
    if (plan.expert_full_bytes!=40*layer_bytes || plan.expert_cache_bytes!=15*layer_bytes ||
        plan.stages[0].cold_bytes || plan.stages[1].cold_bytes!=25*layer_bytes)
        throw std::runtime_error("wrong fixed and cached expert capacity across stages");

    // RAM holds 38 layers. A large bank can eliminate file reads in
    // balanced mode, while a small bank must preserve its sweep space.
    Request req;
    req.window=1024;
    req.matmul=ae::MatmulMode::guarded;
    if (stream_codec(req)!=ae::CodecPolicy::baseline)
        throw std::runtime_error("manual baseline was overridden");
    for (auto [context,sm]:{std::pair{16384u,89},std::pair{131072u,70}}) for (unsigned slots:{640u,2967u}) {
        req.context=context;
        req.auto_codec=sm==70;
        req.codec_policy=req.auto_codec?ae::CodecPolicy::baseline:ae::CodecPolicy::elastic;
        Layout bank;
        bank.resident=0;
        bank.slots=slots;
        bank.host_weights=38*layer_bytes;
        bank.disk_weights=2*layer_bytes;
        const auto cap=bank.device_total();
        bank.select_codec({},req,sm,cap,4);
        const bool fit=slots==2967;
        if (bank.device_total()!=cap || bank.resident!=(fit?2:0) || bank.q6x4!=fit ||
            bank.disk_weights!=(fit?0:2*layer_bytes))
            throw std::runtime_error("elastic placement lost its sweep or left avoidable file reads");
    }
}

void loans() {
    using namespace ae::qwen;
    const SweepSpace bank{8192,SweepSpace::slots_for(8192,1024)};
    if (bank.limit(0,8192,1024)!=8192)
        throw std::runtime_error("reserved bank cannot complete its sweep without KV loans");
    static_assert(SweepSpace::loans(64640,9152)==880);
    static_assert(SweepSpace::loans(64640,9153)==860);
    static_assert(!SweepSpace::loans(64640,64639));
    static_assert(SweepSpace::loans(64640,9153,218)==1078);
    static_assert(SweepSpace::loans(64640,64639,218)==218);
    static_assert(!SweepSpace::loans(64640,64639,23));
    static_assert(SweepSpace::plane_count({0,10})==4 && SweepSpace::plane_count({10,40})==16);
    static_assert(SweepSpace::loans(64640,9152,0,4)==176);
    static_assert(SweepSpace::loans(64640,9152,64,0)==64);
    constexpr unsigned tile=1024;
    constexpr SweepSpace half{64640,512,20,256};
    static_assert(half.lend(9152,0)==440 && half.lend(9153,0)==420);
    static_assert(half.bytes()==64640ull*1024);
    // 8192 residual words do not divide evenly into 144-word KV rows.
    // One more token claims the page that would hold the start of a tile.
    constexpr SweepSpace i8{65536,512,20,ae::kv_words(ae::KvStorage::i8)};
    static_assert(i8.tail(7232,tile)==20 && i8.tail(7233,tile)==0);
    static_assert(i8.lend(52096,0)==60 && i8.lend(52097,0)==40);
    static_assert(i8.offset(20,256)+256*SweepSpace::row/sizeof(float)==i8.offset(0,256));
    static_assert(i8.offset(19,tile)*sizeof(float)+tile*SweepSpace::row==20*i8.bytes());
    // The same spare slots hold fewer residuals, but the same KV tail
    // holds more experts, when the widest IQ projection is smaller than Q6.
    constexpr SweepSpace iq{65536,320,20,144,0,110*4096};
    static_assert(iq.lend(52096,0)==100);
    if (iq.limit(0,65536,tile)!=7*tile || iq.limit(60000,5000,tile)!=tile)
        throw std::runtime_error("IQ sweep overran its physical projection banks");

    // Each 16K plane is one tile wide before any history is committed.
    // A 6K prompt can still keep six tiles in pairs of spare plane tails.
    constexpr SweepSpace small{16384,265,20,512,0,110*4096};
    static_assert(small.stripes(5885,tile,6)==2 && !small.stripes(16384,tile,2));
    if (small.limit(0,5885,tile)!=tile || small.limit(0,5885,tile,true)!=6*tile)
        throw std::runtime_error("IQ stripe capacity did not preserve the arithmetic tile");
    constexpr SweepSpace compact{32768,256,20,144,(512-144)*2048,110*4096};
    for (auto s:{small,compact}) {
        for (unsigned n:{2048u,5885u,8193u,11000u,15400u}) {
            const auto count=(n+tile-1)/tile;
            const auto parts=s.stripes(n,tile,count);
            if (!parts) continue;
            const auto piece=tile*s.row/parts;
            std::vector<size_t> offsets;
            for (unsigned i=0;i<count;++i) for (unsigned j=0;j<parts;++j) {
                const auto at=s.stripe_offset(i,tile,parts)*sizeof(float)+j*s.bytes();
                if (at%s.bytes()<s.bytes()-s.free_bytes(s.capacity,n,s.pitch) ||
                    at+piece>s.planes*s.bytes() || (at+piece-1)/s.bytes()!=at/s.bytes() ||
                    std::ranges::find(offsets,at)!=offsets.end())
                    throw std::runtime_error("IQ stripes overlap another tile or live KV");
                offsets.push_back(at);
            }
        }
    }

    // A 32K prompt on a 64K lane needs no expert space. The following
    // increment uses both stores and must not overwrite the cached prefix.
    const SweepSpace s{65536,512};
    if (s.limit(0,32768,tile)!=32768 || s.limit(32768,32768,tile)!=19*tile)
        throw std::runtime_error("wrong sweep length");
    const unsigned rows=s.limit(8192,56000,tile);
    const auto end=8192+rows;
    const auto parked=s.tail(end,tile);
    if (rows!=39*tile || parked!=20 || s.tail(end+tile,tile)!=20)
        throw std::runtime_error("wrong split across planes");
    for (unsigned i=0;i<parked;++i) {
        const auto at=s.offset(i,tile)*sizeof(float);
        if (at%s.bytes()<end*s.pitch*sizeof(float) || (at+tile*s.row-1)/s.bytes()!=i)
            throw std::runtime_error("residual crossed a live KV boundary");
    }
}

void host_tiers() {
    ae::codec::ExpertAdmission<6> bank(2);
    bank.begin({7,5,0,1,0,0},7);
    if (bank.claim(2)>=0) throw std::runtime_error("cold visitor bypass failed");
    const int a=bank.claim(0), b=bank.claim(1);
    if (a<0 || b<0 || a==b) throw std::runtime_error("host expert alias");
    bank.begin({1,0,0,0,8,6},8);
    if (bank.claim(0)!=a || bank.claim(4)!=b || bank.claim(5)>=0)
        throw std::runtime_error("replaced a live host hit");
    bank.discard(4);
    if (bank.lookup(4)>=0 || bank.claim(5)!=b) throw std::runtime_error("failed host read leaked a slot");

    ae::codec::DecodeBalance decode;
    decode.observe(2,127);
    if (!decode.paused()) throw std::runtime_error("ignored late host gates");
    for (int i=0;i<16;++i) decode.sample();
    decode.observe(150,127);
    if (decode.paused()) throw std::runtime_error("host recovery missed");
}

void check_residency() {
    ae::ExpertCache cache(3, 64);
    cache.begin_wave();
    for (int key : {0, 1, 2}) {
        cache.find(key);
        cache.insert(key);
    }
    for (int i=0;i<8;++i) cache.observe(3); // Reused on another device.
    cache.begin_wave();
    const int pinned=cache.find(0);
    cache.find(3);
    cache.insert(3);
    if (cache.find(0)!=pinned) throw std::runtime_error("active expert evicted");
    cache.begin_wave();
    cache.find(4);
    cache.insert(4);
    if (!cache.contains(3)) throw std::runtime_error("lost migrated expert history");
}

void check_stage_cuts() {
    using namespace ae::qwen;
    Request r;
    if (fixed_stages(r,3)) throw std::runtime_error("automatic partition disabled");
    r.stage_cuts={2,21,39};
    if (fixed_stages(r,4)!=StageCuts{0,2,21,39,40}) throw std::runtime_error("wrong four-stage cuts");
    auto reject=[&](size_t count) {
        try { fixed_stages(r,count); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid stage cuts accepted");
    };
    reject(3);
    const std::vector<unsigned> invalid[]={{1,20},{20,40},{9,9},{13,12}};
    for (const auto& cuts:invalid) {
        r.stage_cuts=cuts;
        reject(3);
    }
    r.stage_cuts={9,26};
    if (fixed_stages(r,3)!=StageCuts{0,9,26,40}) throw std::runtime_error("wrong three-stage cuts");
    r.prefill_helper=true;
    reject(3);
    r.prefill_cuts.swap(r.stage_cuts);
    if (fixed_stages(r,3)!=StageCuts{0,40}) throw std::runtime_error("helper split the primary");
    r=Request{};
    r.stage_cuts={18};
    const auto dual=fixed_stages(r,2);
    r.stream_owner=1;
    reject(2);
    r.stream_owner=0;
    r.split=18;
    reject(2);
    r.stage_cuts.clear();
    if (dual!=StageCuts{0,18,40} || dual!=fixed_stages(r,2)) throw std::runtime_error("dual split mismatch");
}

int main() try {
    check_stage_cuts();
    check_residency();
    host_tiers();
    exchange_batch();
    exchange_windows();
    kv_fit();
    expert_capacity();
    loans();
    incremental();
    rotated_panels();
    phase_change();
    rolling_upload(false);
    rolling_upload(true);
    check_slots<0>();
    check_slots<15>();
    check_slots<0,2>();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
