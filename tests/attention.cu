#include "core/resources.hpp"
#include "backends/gdn.cuh"
#include "backends/memory.hpp"
#include "backends/qsa.cuh"
#include "../tools/opbench_trial.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ae::cuda;

std::mt19937 rng(239);
// Initial copies run on the default stream. Finish them before enqueueing
// work on the nonblocking stream, including device-to-device copies.
struct Data {
    size_t n;
    Buffer storage;
    explicit Data(size_t count, float range = 1) : n(count), storage(count*sizeof(float)) {
        std::uniform_real_distribution<float> distribution(-range, range);
        std::vector<float> initial(n);
        for (auto& x : initial) x = distribution(rng);
        check(cudaMemcpy(ptr(), initial.data(), bytes(), cudaMemcpyHostToDevice));
    }
    Data(const Data& from) : n(from.n), storage(n*sizeof(float)) {
        check(cudaMemcpy(ptr(), from.ptr(), bytes(), cudaMemcpyDeviceToDevice));
    }
    size_t bytes() const { return n*sizeof(float); }
    float* ptr() const { return storage.data<float>(); }
    operator float*() const { return ptr(); }
    std::vector<float> read() const {
        std::vector<float> result(n);
        check(cudaMemcpy(result.data(), ptr(), bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
    void compare(const Data& actual, const char* name, float tolerance = 0) const {
        auto expected = read(), got = actual.read();
        for (size_t i = 0; i < n; ++i)
            if (!std::isfinite(got[i]) || (tolerance ? std::abs(expected[i] - got[i]) > tolerance
                                                    : std::memcmp(&expected[i], &got[i], sizeof(float)) != 0))
                throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
    }
};

// Synthetic timing only. Restart from one snapshot so recurring state
// and in-place query rotation cannot change the workload between samples.
template<typename F>
void measure(cudaStream_t s,const char* name,int rows,F run,std::initializer_list<const Data*> inputs) {
    size_t bytes=0;
    for (auto* x:inputs) bytes+=x->bytes();
    Buffer saved(bytes);
    auto transfer=[&](bool restore) {
        auto* ptr=saved.data<float>();
        for (auto* x:inputs) {
            auto* dst=x->ptr();
            auto* src=ptr;
            if (!restore) std::swap(dst,src);
            check(cudaMemcpyAsync(dst,src,x->bytes(),cudaMemcpyDeviceToDevice,s));
            ptr+=x->n;
        }
    };
    transfer(false);
    std::vector<ae::bench::Trial> trials{{name,[&](float*){run();}}};
    ae::bench::measure_trials(trials,nullptr,9,s,[&]{transfer(true);});
    auto& us=trials.front().us;
    std::sort(us.begin(),us.end());
    std::cout<<name<<' '<<us[us.size()/2]/rows<<" us/row (synthetic median)\n";
}

template<int heads>
void test_delta(bool timing) {
    constexpr int middle = heads==32 ? 259 : 72;
    constexpr int n = 56 + middle + 3, values = heads*128, channels = 4096+values, width = channels+values;
    constexpr bool flash = heads==48;
    Data x(n*width), ba(n*2*heads), conv(4*channels), decay(heads,0), bias(heads), norm(128);
    Data h(3*channels), state(values*128), out(n*values,0);
    Data bh(h), bs(state), bo(out);
    Buffer scratch((heads==32 ? n*gdn_prefill_floats : gdn_35_scratch_floats(n,heads))*sizeof(float));
    std::vector<float> neg(heads,-0.3f);
    check(cudaMemcpy(decay,neg.data(),decay.bytes(),cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    auto single = [&] {
        for (int i=0;i<n;++i) {
            auto* row=x+i*width;
            auto* gates=ba+i*2*heads;
            if constexpr (heads==48) gdn_flash(row,gates,conv,decay,bias,norm,h,state,out+i*values,1,s);
            else if constexpr (heads==16) gdn_35(row,gates,conv,decay,bias,norm,h,state,out+i*values,1,s);
            else gdn(row,gates,conv,decay,bias,norm,h,state,out+i*values,s);
        }
    };
    auto batch = [&] (int start,int size) {
        auto* row=x+start*width;
        auto* gates=ba+start*2*heads;
        auto* dst=bo+start*values;
        if constexpr (heads==16)
            gdn_35(row,gates,conv,decay,bias,norm,bh,bs,dst,size,s,nullptr,0,heads,scratch.data<float>());
        else {
            auto run=flash ? static_cast<decltype(&gdn_batch)>(gdn_flash) : gdn_batch;
            run(row,gates,conv,decay,bias,norm,bh,bs,dst,size,s,scratch.data<float>());
        }
    };
    single();
    batch(0,56);
    batch(56,middle);  // Exercise a partial eight-row tile after nonempty history.
    batch(n-3,2);
    batch(n-1,1);
    s.wait();
    out.compare(bo,"GDN outputs");
    h.compare(bh,"GDN history");
    state.compare(bs,"GDN state");
    if (timing) {
        measure(s,flash ? "Flash GDN single" : "GDN single",n,single,{&h,&state});
        measure(s,flash ? "Flash GDN batched" : "GDN batched",n,[&]{ batch(0,n); },{&bh,&bs});
    }
}

void test_lanes(bool timing) {
    constexpr int n=8, history=3*8192, cells=32*128*128;
    Data x(n*12288), ba(n*64), conv(4*8192), decay(32,.1f), bias(32), norm(128);
    Data h(n*history), state(n*cells), out(n*4096,0), bh(h), bs(state), bo(out);
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    GdnLanes lanes{};
    for (int j=0;j<n;++j) {
        const int slot=(j*5+3)%n;
        lanes.history[j]=bh+slot*history;
        lanes.state[j]=bs+slot*cells;
        gdn(x+j*12288,ba+j*64,conv,decay,bias,norm,h+slot*history,
            state+slot*cells,out+j*4096,s);
    }
    auto run=[&]{ gdn_lanes(x,ba,conv,decay,bias,norm,lanes,bo,n,s); };
    run();
    s.wait();
    out.compare(bo,"GDN lanes outputs");
    h.compare(bh,"GDN lanes history");
    state.compare(bs,"GDN lanes state");
    if (timing) measure(s,"GDN lanes",n,run,{&bh,&bs});
}

// Reuse a captured pair graph across partial acceptances, a drain and
// immediate reuse of an accepted slot by an unrelated request.
void test_deferred_pairs() {
    constexpr int n=4, layers=2, history=3*8192, stride=history+32*128*128, rows=2*n;
    Data x(rows*12288), ba(rows*64), conv(4*8192), decay(32,.1f), bias(32), norm(128);
    Data expected(n*layers*stride), actual(expected), out(layers*rows*4096,0), replay(out);
    Buffer normal(n*layers*sizeof(GdnUpdate)), delayed(n*layers*sizeof(GdnUpdate)), mask(sizeof(int));
    GdnLanes lhs[layers]{}, rhs[layers]{};
    GdnPrefix a{}, b{};
    for (int i=0;i<n;++i) {
        const int base=((3*i+1)%n)*layers*stride;
        a.history[i]=expected+base;
        b.history[i]=actual+base;
        for (int j=0;j<layers;++j) {
            const int p=base+j*stride;
            lhs[j].history[i]=expected+p;
            lhs[j].state[i]=expected+p+history;
            rhs[j].history[i]=actual+p;
            rhs[j].state[i]=actual+p+history;
        }
    }
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    Graph graph;
    graph.record(s,[&] {
        for (int j=0;j<layers;++j)
            gdn_resume(x,ba,conv,decay,bias,norm,rhs[j],replay+j*rows*4096,n,
                       delayed.data<GdnUpdate>()+j*n,mask.data<int>(),s);
    });
    int pending=0;
    for (int bits:{5,15,0,10,1,0}) {
        check(cudaMemcpyAsync(mask.data(),&pending,sizeof(int),cudaMemcpyHostToDevice,s));
        for (int j=0;j<layers;++j)
            gdn_verify(x,ba,conv,decay,bias,norm,lhs[j],out+j*rows*4096,n,2,
                       normal.data<GdnUpdate>()+j*n,s);
        graph.launch(s);
        for (int i=0;i<n;++i) a.accepted[i]=b.accepted[i]=(bits>>i)&1;
        gdn_commit(a,normal.data<GdnUpdate>(),layers,n,2,s);
        if (bits) gdn_defer(b,delayed.data<GdnUpdate>(),layers,n,s);
        const bool drain=bits==10;
        if (drain) gdn_drain(b,delayed.data<GdnUpdate>(),layers,n,s);
        s.wait();
        out.compare(replay,"GDN deferred graph outputs");
        if (drain || !bits) expected.compare(actual,"GDN deferred state and history");
        if (drain) {
            check(cudaMemsetAsync(a.history[1],0,layers*stride*sizeof(float),s));
            check(cudaMemsetAsync(b.history[1],0,layers*stride*sizeof(float),s));
        }
        pending=drain?0:bits;
    }
}

void test_verify() {
    constexpr int n=4, steps=4, layers=2, history=3*8192, stride=history+32*128*128;
    Data x(n*steps*12288), ba(n*steps*64), conv(4*8192), decay(32,.1f), bias(32), norm(128);
    Data initial(n*layers*stride), expected(initial), actual(initial);
    Data out(n*steps*4096,0), verify(out);
    Buffer journal(layers*n*(steps-1)*sizeof(GdnUpdate));
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    GdnPrefix committed{};
    for (int layer=0;layer<layers;++layer) {
        GdnLanes lanes{};
        for (int i=0;i<n;++i) {
            // First-reject, partial and full acceptance in a single launch.
            const int slot=(i+1)%n, base=slot*layers*stride, p=base+layer*stride;
            committed.history[i]=actual+base;
            committed.accepted[i]=i;
            lanes.history[i]=actual+p;
            lanes.state[i]=actual+p+history;
            for (int j=0;j<steps;++j) {
                const int row=i*steps+j;
                gdn(x+row*12288,ba+row*64,conv,decay,bias,norm,initial+p,initial+p+history,out+row*4096,s);
                if (j==i) check(cudaMemcpyAsync(expected+p,initial+p,stride*sizeof(float),cudaMemcpyDeviceToDevice,s));
            }
        }
        gdn_verify(x,ba,conv,decay,bias,norm,lanes,verify,n,steps,
                   journal.data<GdnUpdate>()+layer*n*(steps-1),s);
        s.wait();
        out.compare(verify,"GDN speculative rows");
    }
    gdn_commit(committed,journal.data<GdnUpdate>(),layers,n,steps,s);
    s.wait();
    expected.compare(actual,"GDN committed prefixes");
}

template<int steps>
void test_paged_lanes(bool timing) {
    constexpr int n=steps==2?qsa_lane_rows/2:4, rows=n*steps, cap=2112, pitch=cap/4, extent=cap*512;
    const int positions[]={31,2047,2051,2109,126,127,2046,2050};
    Data q(rows*8192), k(rows*512), v(rows*512), qn(256), kn(256);
    Data keys(n*extent), values(n*extent), out(rows*4096,0);
    Data iq(rows*512), ik(rows*128), iqn(128), ikn(128);
    Data pools(n*pitch*128), tail(n*384), scores(rows*pitch,0);
    Data bq(q), bk(keys), bv(values), bo(out), biq(iq), bp(pools), bt(tail), bs(scores);
    Data selector_q(iq), selector_pools(pools), selector_tail(tail);
    Data append_pools(pools), append_tail(tail);
    const auto raw=ik.read();
    auto expected=tail.read();
    Buffer ids(rows*512*sizeof(int)), scratch(rows*qsa_partial_floats*sizeof(float)), cursors(n*sizeof(int));
    int pages[cap/qsa_page_tokens];
    std::iota(std::rbegin(pages),std::rend(pages),0);
    Buffer table(sizeof pages);
    check(cudaMemcpy(table.data(),pages,sizeof pages,cudaMemcpyHostToDevice));
    check(cudaMemcpy(cursors.data(),positions,n*sizeof(int),cudaMemcpyHostToDevice));
    QsaLanes lanes{};
    lanes.steps=steps;
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    for (int i=0;i<n;++i) {
        const int j=i*steps;
        // Only new keys in the last incomplete group may replace tail slots.
        for (int r=0;r<steps;++r) {
            const int pos=positions[i]+r;
            if (pos/4==(positions[i]+steps)/4)
                std::copy_n(raw.data()+(j+r)*128,128,expected.data()+(3*i+pos%4)*128);
        }
        QsaIndex idx{iq+j*512,ik+j*128,iqn,ikn,pools+i*pitch*128,tail+i*384,scores+j*pitch,
                     ids.data<int>()+j*512,cap,table.data<int>(),scratch.data<float>()+j*qsa_partial_floats};
        qsa_indexed(q+j*8192,k+j*512,v+j*512,qn,kn,keys+i*extent,values+i*extent,
                    out+j*4096,idx,positions[i],steps,nullptr,s);
        idx.q=biq+j*512;
        idx.pools=bp+i*pitch*128;
        idx.tail=bt+i*384;
        idx.scores=bs+j*pitch;
        lanes.rows[i]={bk+i*extent,bv+i*extent,0,idx,cursors.data<int>()+i};
    }
    check(cudaMemsetAsync(ids.data(),0,rows*512*sizeof(int),s));
    auto run=[&]{ qsa_lanes(bq,k,v,qn,kn,bo,lanes,n,s); };
    run();
    s.wait();
    out.compare(bo,"QSA lane outputs");
    keys.compare(bk,"QSA lane keys");
    values.compare(bv,"QSA lane values");
    pools.compare(bp,"QSA lane pools");
    tail.compare(bt,"QSA lane tails");
    if (expected!=tail.read()) throw std::runtime_error("QSA tail slots disagree with raw keys");
    scores.compare(bs,"QSA lane scores");
    if (timing) measure(s,"QSA paged lanes",rows,run,{&bq,&biq,&bt});

    // Flash selects groups independently. MTP history only appends keys.
    // Both must commit the same pools across partial four-token groups.
    check(cudaMemsetAsync(bs.ptr(),0,bs.bytes(),s));
    for (int i=0;i<n;++i) {
        auto& lane=lanes.rows[i];
        auto idx=lane.index;
        idx.q=selector_q+i*steps*512;
        idx.pools=selector_pools+i*pitch*128;
        idx.tail=selector_tail+i*384;
        qsa_select(idx,0,steps,s,lane.cursor);
        lane.index.pools=append_pools+i*pitch*128;
        lane.index.tail=append_tail+i*384;
    }
    qsa_append_lanes(k,v,kn,lanes,n,s);
    s.wait();
    pools.compare(selector_pools,"QSA selector pools");
    tail.compare(selector_tail,"QSA selector tails");
    scores.compare(bs,"QSA selector scores");
    pools.compare(append_pools,"QSA append pools");
    tail.compare(append_tail,"QSA append tails");
}

void test_attention(bool timing) {
    constexpr int n = 131, start = qsa_dense_limit - n;
    Data q(n*8192), k(n*512), v(n*512), qn(256), kn(256);
    Data keys(2048*512), values(2048*512), out(n*4096,0);
    Data bq(q), bk(keys), bv(values), bo(out), original(q);
    Buffer scratch(qsa_partial_floats*qsa_split_rows*sizeof(float));
    float* partials = nullptr;
    std::vector<int> positions(n);
    for (int i=0;i<n;++i) positions[i]=start+i;
    Buffer pos(n*sizeof(int));
    check(cudaMemcpy(pos.data(),positions.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    auto single = [&] {
        for (int i=0;i<n;++i)
            qsa(q+i*8192,k+i*512,v+i*512,qn,kn,keys,values,out+i*4096,pos.data<int>()+i,s,partials);
    };
    auto batch = [&] (int offset,int size) {
        qsa_batch(bq+offset*8192,k+offset*512,v+offset*512,qn,kn,bk,bv,bo+offset*4096,start+offset,size,s,partials);
    };
    single();
    batch(0,3);
    batch(3,128);
    s.wait();
    out.compare(bo,"QSA outputs");
    keys.compare(bk,"QSA keys");
    values.compare(bv,"QSA values");
    q.compare(bq,"QSA queries");
    Data reference(out);
    check(cudaStreamSynchronize(nullptr));
    if (timing) measure(s,"QSA serial sum",n,single,{&q});
    check(cudaMemcpyAsync(q,original.ptr(),q.bytes(),cudaMemcpyDeviceToDevice,s));
    check(cudaMemcpyAsync(bq,original.ptr(),q.bytes(),cudaMemcpyDeviceToDevice,s));
    partials = scratch.data<float>();
    single();
    batch(0,n);
    s.wait();
    out.compare(bo,"QSA split step/batch");
    reference.compare(out,"QSA split/serial",1e-5f);
    if (timing) {
        measure(s,"QSA split single",n,single,{&q});
        measure(s,"QSA split batched",n,[&]{ batch(0,n); },{&bq});
    }
}

void test_sparse(int capacity, int start, int n, bool timing) {
    constexpr int page = qsa_page_tokens;
    const int pitch = (capacity + 3) / 4;
    Data q(n*8192), k(n*512), v(n*512), qn(256), kn(256);
    Data keys(capacity*512), values(capacity*512), out(n*4096,0);
    Data iq(n*512), ik(n*128), iqn(128), ikn(128);
    Data pools(pitch*128), tail(3*128), scores(n*pitch,0);
    Buffer ids(n*qsa_selected*sizeof(int)), page_map(capacity/page*sizeof(int)), pos(n*sizeof(int));
    std::vector<int> pages(capacity/page), positions(n);
    std::iota(positions.begin(),positions.end(),start);
    std::iota(pages.rbegin(),pages.rend(),0);
    check(cudaMemcpy(page_map.data(),pages.data(),pages.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(pos.data(),positions.data(),n*sizeof(int),cudaMemcpyHostToDevice));
    // A complete tie must select the earliest groups.
    check(cudaMemset(iq+15*512,0,512*sizeof(float)));
    if (n > qsa_score_rows) check(cudaMemset(iq+(n-7)*512,0,512*sizeof(float)));
    Data bq(q), bk(keys), bv(values), bo(out), biq(iq), bp(pools), bt(tail);
    Data bs(std::min(n,qsa_score_rows)*pitch,0);
    Buffer bids(n*qsa_selected*sizeof(int));
    for (int i = 0; i < int(pages.size()); ++i) {
        const int offset = i * page * 512, to = pages[i] * page * 512;
        check(cudaMemcpy(bk+to,keys+offset,page*512*sizeof(float),cudaMemcpyDeviceToDevice));
        check(cudaMemcpy(bv+to,values+offset,page*512*sizeof(float),cudaMemcpyDeviceToDevice));
    }
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    Buffer scratch(qsa_partial_floats*qsa_split_rows*sizeof(float));
    auto single = [&] {
        for (int i=0;i<n;++i) {
            QsaIndex idx{iq+i*512,ik+i*128,iqn,ikn,pools,tail,scores+i*pitch,
                         ids.data<int>()+i*qsa_selected,capacity,nullptr,scratch.data<float>()};
            qsa_indexed(q+i*8192,k+i*512,v+i*512,qn,kn,keys,values,out+i*4096,idx,
                        0,1,pos.data<int>()+i,s);
        }
    };
    auto batch = [&] (int i,int size) {
        float* block = n <= qsa_score_rows ? bs + i*pitch : bs.ptr();
        QsaIndex idx{biq+i*512,ik+i*128,iqn,ikn,bp,bt,block,
                     bids.data<int>()+i*qsa_selected,capacity,page_map.data<int>(),scratch.data<float>()};
        qsa_indexed(bq+i*8192,k+i*512,v+i*512,qn,kn,bk,bv,bo+i*4096,idx,
                    start+i,size,nullptr,s);
    };
    single();
    batch(0,3);
    batch(3,n-9);
    batch(n-6,5);
    batch(n-1,1);
    s.wait();
    out.compare(bo,"paged QSA outputs");
    pools.compare(bp,"index pools");
    tail.compare(bt,"index tail");
    if (n <= qsa_score_rows) scores.compare(bs,"index scores");
    auto logits = scores.read();
    std::vector<int> picked(n*qsa_selected), individual(picked.size());
    check(cudaMemcpy(picked.data(),bids.data(),picked.size()*sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(individual.data(),ids.data(),individual.size()*sizeof(int),cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const int groups = (start+i+1)/4;
        if (groups <= qsa_selected) continue;
        std::vector<int> sorted(groups);
        std::iota(sorted.begin(),sorted.end(),0);
        std::stable_sort(sorted.begin(),sorted.end(),[&](int a, int b) {
            return logits[i*pitch+a] > logits[i*pitch+b];
        });
        sorted.resize(qsa_selected);
        std::sort(sorted.begin(),sorted.end());
        if (!std::equal(sorted.begin(),sorted.end(),picked.begin()+i*qsa_selected) ||
            !std::equal(sorted.begin(),sorted.end(),individual.begin()+i*qsa_selected))
            throw std::runtime_error("index selection mismatch at " + std::to_string(start+i));
    }
    if (timing) {
        std::cout << "context " << start+n << '\n';
        measure(s,"QSA indexed single",n,single,{&q,&iq,&tail});
        measure(s,"QSA indexed paged batch",n,[&]{ batch(0,n); },{&bq,&biq,&bt});
    }
}

// The selected groups span both sides of the FP32/INT8 boundary. Compare
// sparse prefill against split decode and the scalar cache reader.
void test_prefix8(bool timing) {
    constexpr int start=4096, n=523, capacity=start+n, pitch=(capacity+3)/4;
    constexpr auto storage=ae::KvStorage::prefix8;
    constexpr auto words=ae::kv_extent(storage,capacity);
    Data k(capacity*512), v(capacity*512), keys(words), values(words), qn(256), kn(256);
    Data q(n*8192), iq(n*512), ik(n*128), iqn(128), ikn(128), pools(pitch*128), tail(384);
    Data scores(qsa_score_rows*pitch), prefill(n*4096), decode(n*4096), serial(n*4096);
    Buffer selected(n*512*sizeof(int)), partial(qsa_partial_floats*qsa_split_rows*sizeof(float));
    Data query(q), index(iq);
    check(cudaStreamSynchronize(nullptr));
    Stream s;
    qsa_append(k,v,kn,keys,values,{},0,start,s,storage);
    auto run=[&](Data& output,int batch,bool split) {
        for (int i=0;i<n;i+=batch) {
            QsaIndex idx{index+i*512,ik+i*128,iqn,ikn,pools,tail,scores,selected.data<int>(),
                         capacity,nullptr,split ? partial.data<float>() : nullptr};
            QsaLane lane{keys,values,start+i,idx,nullptr,storage};
            qsa_indexed(query+i*8192,k+(start+i)*512,v+(start+i)*512,qn,kn,
                        output+i*4096,lane,std::min(batch,n-i),s);
        }
    };
    auto restore=[&] {
        check(cudaMemcpyAsync(query,q,q.bytes(),cudaMemcpyDeviceToDevice,s));
        check(cudaMemcpyAsync(index,iq,iq.bytes(),cudaMemcpyDeviceToDevice,s));
    };
    run(prefill,n,true);
    restore();
    run(decode,3,true);
    restore();
    run(serial,n,false);
    s.wait();
    prefill.compare(decode,"prefix8 split decode");
    prefill.compare(serial,"prefix8 scalar read",1e-5f);
    if (timing) {
        restore();
        measure(s,"QSA prefix8 prefill",n,[&]{run(prefill,n,true);},{&query,&index});
        restore();
        measure(s,"QSA prefix8 verify",n,[&]{run(decode,3,true);},{&query,&index});
    }
}

// Cut between the two rows sharing an access order. A different next
// selection must not change the first row's FP32 summation order.
void test_sparse_prefix(bool mma) {
    constexpr int capacity=8192, start=4096, n=523, cut=257, pitch=capacity/4;
    Data q(n*8192), k(n*512), v(n*512), iq(n*512), ik(n*128);
    Data qn(256), kn(256), iqn(128), ikn(128), keys(capacity*512), values(capacity*512);
    Data pools(pitch*128), tail(384), scores(qsa_score_rows*pitch), out(n*4096);
    Buffer selected(n*512*sizeof(int)), partial(qsa_partial_floats*qsa_split_rows*sizeof(float));
    constexpr size_t bytes=(start+n)/4*5120;
    Buffer packed(bytes);
    Stream s;
    auto run=[&](bool late,size_t available,bool fast=false) {
        Data query(q), index_query(iq);
        check(cudaStreamSynchronize(nullptr));
        QsaIndex idx{index_query,ik,iqn,ikn,pools,tail,scores,selected.data<int>(),
                     capacity,nullptr,partial.data<float>()};
        QsaLane lane{keys,values,start,idx};
        qsa_indexed(query,k,v,qn,kn,out,lane,n,s,{packed.data<float>(),available,late,fast});
        s.wait();
        return out.read();
    };
    auto strict=run(false,bytes);
    if (run(true,bytes-1)!=strict) throw std::runtime_error("QSA used undersized scratch");
    auto reference=run(true,bytes);
    if ((reference!=strict)!=mma) throw std::runtime_error("QSA join20 dispatch");
    // Half tiles straddle the retired score arena and the recurrence scratch.
    constexpr size_t extra=(start+n)/4*4096-size_t(pitch)*qsa_score_rows*sizeof(float);
    if (run(true,extra-1,true)!=strict) throw std::runtime_error("QSA half scratch overrun");
    auto fast=run(true,extra,true);
    if ((fast!=strict)!=mma) throw std::runtime_error("QSA half dispatch");
    for (size_t i=0;i<fast.size();++i)
        if (!(std::abs(fast[i]-strict[i])<0.001f)) throw std::runtime_error("QSA half tile mismatch");
    auto choices=ae::bench::read(selected.data<int>(),n*512,s);
    auto replace=[&](Data& x,int width) {
        Data suffix((n-cut)*width);
        check(cudaMemcpy(x+cut*width,suffix,suffix.bytes(),cudaMemcpyDeviceToDevice));
    };
    replace(q,8192); replace(k,512); replace(v,512); replace(iq,512); replace(ik,128);
    auto suffix=run(true,extra,true);
    if (std::memcmp(fast.data(),suffix.data(),cut*4096*sizeof(float)))
        throw std::runtime_error("QSA half changed prefix");
    auto changed=run(true,bytes);
    auto ids=ae::bench::read(selected.data<int>(),n*512,s);
    if (std::memcmp(reference.data(),changed.data(),cut*4096*sizeof(float)) ||
        std::memcmp(choices.data(),ids.data(),cut*512*sizeof(int)) ||
        !std::memcmp(choices.data()+cut*512,ids.data()+cut*512,512*sizeof(int)))
        throw std::runtime_error("QSA changed prefix or identical next selection");
}

}

int main(int argc, char**) try {
    ae::require_cuda_host();
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device,0));
    std::cout << device.name << '\n';
    test_delta<32>(argc>1);
    test_delta<16>(false);
    test_lanes(argc>1);
    test_verify();
    test_paged_lanes<1>(argc>1);
    test_paged_lanes<2>(false);
    test_attention(argc>1);
    // Exercise both split widths and both prefill widths. Include an
    // incomplete stripe, the 8192-pool boundary and score scratch reuse.
    // End with three live tail keys so every tail slot must match.
    test_sparse(2112,2040,23,argc>1);
    test_sparse(32896,32761,74,argc>1);
    // The middle batch starts odd and crosses into sparse attention.
    test_sparse(2688,2040,647,argc>1);
    // The middle 1313 rows cross 8192 pools, then reuse packed keys on
    // the last 289 rows. Their final single-row tile forces a tied retry.
    test_sparse(34368,32761,1322,argc>1);
    test_delta<48>(argc>1);
    test_deferred_pairs();
    test_sparse_prefix(device.major>=8);
    test_prefix8(argc>1);
    std::cout << "GDN and QSA batches match individual steps bit for bit.\n";
} catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
}
