// Fixed-ID history edit differential. The real Qwen tokenizer/controller and
// CpuState storage/copy/index primitives are exercised with a synthetic
// byte-complete vocabulary and projected-state markers, not model weights.
// CPU production currently runs cold only: this is a cache admission and
// recovery oracle for a future integration, not a test of live CPU caching.
#include "backends/cpu_ple.hpp"
#include "backends/cpu_qwen_qsa.hpp"
#include "execution/qwen_cpu_state.hpp"
#include "execution/stq_prefix.hpp"
#include "model/qwen_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ae::qwen;
using ae::stq::Prefix;
using Source=Prefix::Source;
using ae::cpu::QsaHostCandidate;
constexpr unsigned width=128,threshold=2052,capacity=2304,window=16;
using IDs=std::vector<int>;

void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}
std::string utf8(unsigned cp) {
    if (cp<128) return std::string(1,char(cp));
    return {char(0xc0|(cp>>6)),char(0x80|(cp&63))};
}
Tokenizer tokenizer() {
    // Real Qwen byte-BPE and template implementation; synthetic vocabulary
    // including a merge that makes some edited byte prefixes tokenize anew.
    std::vector<std::string> pieces(vocab),types(vocab,"3");
    unsigned spare=256;
    for (unsigned b=0;b<256;++b) {
        const bool printable=(b>=33 && b<=126)||(b>=161 && b<=172)||b>=174;
        pieces[b]=utf8(printable?b:spare++);types[b]="1";
    }
    for (int i=256;i<vocab;++i) pieces[i]="<unused-"+std::to_string(i)+">";
    pieces[270]="ab";types[270]="1";
    pieces[248044]="<|endoftext|>";pieces[248045]="<|im_start|>";pieces[248046]="<|im_end|>";
    pieces[248068]="<think>";pieces[248069]="</think>";
    pieces[248058]="<tool_call>";pieces[248059]="</tool_call>";
    pieces[248053]="<|vision_start|>";pieces[248054]="<|vision_end|>";pieces[248056]="<|image_pad|>";
    return Tokenizer("qwen4",std::move(pieces),std::move(types),{"a b"});
}
std::size_t common(std::span<const int> a,std::span<const int> b) {
    std::size_t i=0;
    while (i<a.size() && i<b.size() && a[i]==b[i]) ++i;
    return i;
}
constexpr std::array<std::uint64_t,3> factors{17,53,101};
constexpr auto bases=[] { std::array<int,16> a{};for(int i=0;i<16;++i)a[i]=i*127;return a; }();
constexpr auto sizes=[] { std::array<int,16> a{};a.fill(127);return a; }();
constexpr int boundary=248044;
const PleIndex ple_index(boundary,factors,bases,sizes,16*127);

std::array<int,16> expected_ple(std::span<const int> ids,std::size_t p) {
    // Direct last-three lookup without sharing the production iteration.
    int a=p?ids[p-1]:boundary;
    int b=p>=2 && a!=boundary?ids[p-2]:boundary;
    const auto h1=factors[0]*ids[p]^factors[1]*a;
    const auto h2=h1^factors[2]*b;
    std::array<int,16> out;
    for (unsigned j=0;j<16;++j) out[j]=bases[j]+int((j<8?h1:h2)%sizes[j]);
    return out;
}
float raw_key(int token,std::size_t p,unsigned layer,unsigned j) {
    return float(int((unsigned(token)*13+p*7+layer*5+j*17)%101)-50)/64;
}
std::array<double,width> expected_pool(std::span<const int> ids,std::size_t group,unsigned layer) {
    std::array<double,width> row{};
    double squares=0;
    for (unsigned j=0;j<width;++j) {
        for (std::size_t t=4*group;t<4*(group+1);++t)
            row[j]+=raw_key(ids[t],t,layer,j)*.25;
        squares+=row[j]*row[j];
    }
    for (auto& x:row) x/=std::sqrt(squares/width+1e-6);
    for (unsigned d=0;d<32;++d) {
        const double angle=4*group/std::pow(1e7,double(d)/32.);
        const auto a=row[d],b=row[d+32];
        row[d]=a*std::cos(angle)-b*std::sin(angle);
        row[d+32]=a*std::sin(angle)+b*std::cos(angle);
    }
    return row;
}

// Each committed token leaves distinguishable causal markers in every
// layer. The PLE ring and recurrent marker are synthetic; QSA pool append
// and selected-group computation use real projected CPU primitives. No
// synthetic marker is asserted to equal a real model hidden state.
class Lane {
    CpuStateLayout layout_{capacity,window};
    std::vector<float> storage_=std::vector<float>(layout_.floats(),-777.f);
    CpuState state_{layout_,storage_};
    std::array<float,width> norm_{};
public:
    Lane(){norm_.fill(1.f);}
    std::size_t position() const {return state_.position();}
    void reset(){state_.reset();}
    void restore(const Lane& source){state_.copy_committed_from(source.state_);}

    void advance(std::span<const int> ids,std::size_t end,std::size_t tile) {
        check(position()<=end && end<=ids.size() && end<=capacity && tile && tile<=window,
              "invalid fixture replay range");
        for (auto start=position();start<end;) {
            auto rows=std::min(tile,end-start);
            check(state_.begin(rows)==start,"tile cursor");
            for (std::size_t p=start;p<start+rows;++p) {
                int token=ids[p];
                auto ngram=ple_index.ple_rows(ids.first(p+1));
                check(ngram==expected_ple(ids,p),"PLE causal n-gram");
                auto ring=state_.ple().subspan(p%9*8192,8192);
                // Populate the complete synthetic ring row, not just a
                // sparse set of endpoints: a partial copy cannot hide in
                // zeros between the marker channels.
                for (unsigned j=0;j<16;++j)
                    std::fill_n(ring.begin()+j*512,512,float(ngram[j]+1));
                for (unsigned layer=0;layer<40;++layer) if (layer%4!=3) {
                    auto g=state_.gdn(layer);
                    // Exact bounded integer recurrence; intentionally
                    // depends on all prior rows, not only the final token.
                    const std::array<std::size_t,6> markers{
                        0,129,g.matrix.size()/4+17,g.matrix.size()/2+31,
                        3*g.matrix.size()/4+5,g.matrix.size()-1};
                    for (std::size_t j=0;j<markers.size();++j) {
                        auto& value=g.matrix[markers[j]];
                        value=float(1+(unsigned(value)*(3+unsigned(j)*2)+unsigned(token)+layer+j)%4093);
                    }
                    constexpr auto pitch=CpuStateLayout::Gdn::channels;
                    for (unsigned j:{0u,129u,pitch/4+17,pitch/2+31,3*pitch/4+5,pitch-1}) {
                        g.history[j]=g.history[pitch+j];
                        g.history[pitch+j]=g.history[2*pitch+j];
                        g.history[2*pitch+j]=float(token+layer+j);
                    }
                } else {
                    auto kv=state_.kv(layer);
                    auto k=kv.keys.subspan(p*512,512),v=kv.values.subspan(p*512,512);
                    for (unsigned j=0;j<512;++j) {
                        k[j]=raw_key(token,p,layer,j);
                        v[j]=raw_key(token,p,layer+1,j);
                    }
                }
            }
            for (unsigned layer=3;layer<40;layer+=4) {
                std::array<float,window*width> raw{};
                for (std::size_t i=0;i<rows;++i)
                    for (unsigned j=0;j<width;++j)
                        raw[i*width+j]=raw_key(ids[start+i],start+i,layer,j);
                ae::cpu::qsa_index_append(state_.index(layer),start,std::span(raw).first(rows*width),norm_);
            }
            state_.commit();start+=rows;
        }
    }

    // Exercise actual projected CPU layer inputs for one row after a
    // restored boundary, without modifying the synthetic checkpoint.
    // This tests whether the reconstructed state produces the same next
    // outputs, not whether our seeded prefix represents real model math.
    std::vector<float> native_next(int token) const {
        using namespace ae::cpu;
        const auto pos=position();
        auto input=[&](std::size_t count,unsigned salt) {
            std::vector<float> row(count);
            for (unsigned j=0;j<count;++j) row[j]=raw_key(token,pos,salt,j)/8;
            return row;
        };
        auto clone=[](std::span<const float> x){return std::vector<float>(x.begin(),x.end());};
        auto residual=input(8192,0),pk=input(8192,1),pv=input(2048,2);
        std::vector<float> pn(8192,1.f),pc(4*8192,.25f);
        auto ring=clone(state_.ple());
        apply_ple({2048,4},pos,1,residual,pk,pv,{pn,pn,pn,pc},ring);
        std::vector<float> result=residual;
        auto append=[&](const auto& row){result.insert(result.end(),row.begin(),row.end());};
        append(ring);

        using G=CpuStateLayout::Gdn;
        auto qkv=input(G::channels,3),z=input(G::values,4),beta=input(G::heads,5),alpha=input(G::heads,6);
        std::vector<float> conv(4*G::channels,.25f),decay(G::heads,-.25f),bias(G::heads),
            gn(G::width,1.f),gout(G::values),gs(G::channels);
        auto h=clone(state_.gdn(0).history),m=clone(state_.gdn(0).matrix);
        ae::Workers workers(1);
        gdn_host<32>({1,{qkv,G::channels},{z,G::values},{beta,G::heads},{alpha,G::heads}},
                     {conv,decay,bias,gn},{h,m},gout,gs,workers);
        append(gout);append(h);append(m);

        auto kv=state_.kv(3);auto ix=state_.index(3);
        auto k=clone(kv.keys),v=clone(kv.values),pools=clone(ix.pools),tail=clone(ix.tail);
        QwenQsaState qstate{k,v,{pools,tail},pos};
        auto q=input(qwen_qsa_query,7),rk=input(qwen_qsa_kv,8),rv=input(qwen_qsa_kv,9),
            iq=input(4*width,10),ik=input(width,11);
        std::vector<float> qn(256,1.f),out(qwen_qsa_output),scratch(qwen_qsa_query),
            raw_tail(3*width),scores(qwen_qsa_max_visible);
        std::vector<std::size_t> slots(scores.size());
        std::array<int,512> selected;
        std::array<QsaHostCandidate,512> candidates;
        qwen_qsa(qstate,{q,rk,rv,iq,ik},{qn,qn,norm_,norm_},out,
            {scratch,raw_tail,selected,candidates,{slots,scores}});
        check(qstate.position==pos+1,"native QSA next cursor");
        append(out);
        append(std::span(k).subspan(pos*qwen_qsa_kv,qwen_qsa_kv));
        append(std::span(v).subspan(pos*qwen_qsa_kv,qwen_qsa_kv));
        append(std::span(pools).first((pos+1)/4*width));
        append(std::span(tail).first((pos+1)%4*width));
        if ((pos+1)/4>512) for (int id:selected) result.push_back(float(id));
        return result;
    }

    void equivalent(const Lane& cold,std::span<const int> ids) const {
        check(position()==cold.position() && position()>0 && position()<=ids.size(),"recovery cursor");
        const auto n=position();
        auto same=[](std::span<const float> a,std::span<const float> b,const char* reason) {
            check(a.size()==b.size() && std::equal(a.begin(),a.end(),b.begin()),reason);
        };
        same(state_.ple(),cold.state_.ple(),"PLE ring changed after edit/restore");
        for (unsigned layer=0;layer<40;++layer) if (layer%4!=3) {
            const auto x=state_.gdn(layer),y=cold.state_.gdn(layer);
            same(x.history,y.history,"GDN history changed after edit/restore");
            same(x.matrix,y.matrix,"GDN recurrence changed after edit/restore");
        } else {
            const auto x=state_.kv(layer),y=cold.state_.kv(layer);
            same(x.keys.first(n*512),y.keys.first(n*512),"visible K changed after edit");
            same(x.values.first(n*512),y.values.first(n*512),"visible V changed after edit");
            const auto a=state_.index(layer),b=cold.state_.index(layer);
            same(a.pools.first(n/4*width),b.pools.first(n/4*width),"completed QSA pool changed");
            same(a.tail.first(n%4*width),b.tail.first(n%4*width),"live QSA tail changed");
            // Independently rebuild the most recent complete group from
            // its four immutable inputs. Do not mistake the unfinished
            // trailing group for a completed pool.
            if (n/4) {
                const auto g=n/4-1;
                const auto want=expected_pool(ids,g,layer);
                for (unsigned j=0;j<width;++j)
                    check(std::abs(a.pools[g*width+j]-want[j])<5e-4,"wrong completed QSA pool");
            }
            // A directly token-derived tail oracle detects a common stale
            // suffix error even if both paths make the same mistake.
            for (std::size_t r=0;r<n%4;++r)
                for (unsigned j=0;j<width;++j)
                    check(a.tail[r*width+j]==raw_key(ids[n-n%4+r],n-n%4+r,layer,j),"tail used wrong token");
            std::array<float,4*width> q{};
            for (unsigned j=0;j<q.size();++j) q[j]=raw_key(ids[n-1],n-1,layer,j);
            std::array<int,512> ia,ib;
            std::array<QsaHostCandidate,512> sa,sb;
            const auto ga=ae::cpu::qsa_index_select(a.pools,n-1,q,norm_,ia,sa);
            const auto gb=ae::cpu::qsa_index_select(b.pools,n-1,q,norm_,ib,sb);
            check(ga.size()==(n>=threshold?512u:0u) && std::ranges::equal(ga,gb),
                  "QSA dense/sparse boundary or selected groups changed");
        }
    }
};

struct Replay {
    Lane live,checkpoint,cold;
    Prefix prefix;
    unsigned verified=0,native_probes=0,restored_probes=0;
    void compare_next(const IDs& prompt,std::size_t pos) {
        check(pos<prompt.size() && live.position()==pos && cold.position()==pos,"invalid native probe boundary");
        const auto a=live.native_next(prompt[pos]),b=cold.native_next(prompt[pos]);
        check(a==b,"native next PLE/GDN/QSA state or output differs");
        ++native_probes;
    }
    void run(const IDs& prompt,Source source,std::size_t overlap,std::size_t restored) {
        check(common(prefix.history,prompt)==overlap,"fixture token overlap");
        const auto resume=prefix.match(prompt,false);
        check(resume.source==source && resume.rows==int(restored) && resume.common_tokens==int(overlap),
              "prefix admission differs from token oracle");
        check(restored<prompt.size(),"next logits require a final row");
        if (source==Source::cold) live.reset();
        if (source==Source::checkpoint) live.restore(checkpoint);
        cold.reset();
        if (restored) {
            cold.advance(prompt,restored,13);
            live.equivalent(cold,prompt);++verified;
            if (source==Source::checkpoint && restored<prompt.size()) {
                compare_next(prompt,restored);
                ++restored_probes;
            }
        }
        // Rebuild from zero with a different tile partition. Compare each
        // side of the true sparse threshold and every materialized end.
        for (std::size_t end:{std::size_t(threshold-1),std::size_t(threshold),
                            std::size_t(threshold+1),prompt.size()}) {
            if (end<=restored || end>prompt.size() || end<=live.position()) continue;
            live.advance(prompt,end,7);cold.advance(prompt,end,13);
            live.equivalent(cold,prompt);++verified;
            if ((end==threshold-1 || end==threshold) && end<prompt.size()) {
                compare_next(prompt,end);
            }
        }
        check(live.position()==prompt.size(),"incomplete replay");
        checkpoint.restore(live);
        prefix={prompt,int(prompt.size()),std::nullopt};
    }
    void materialize(const IDs& full,std::size_t end) {
        check(common(prefix.history,full)==prefix.history.size() && end<full.size() && end>=prefix.history.size(),
              "generated prefix must exclude last sampled row");
        live.advance(full,end,7);cold.advance(full,end,13);
        live.equivalent(cold,full);++verified;
        prefix.history.assign(full.begin(),full.begin()+end);
    }
};

void scenarios() {
    auto tok=tokenizer();
    const std::array tools{std::string(R"({"type":"function","function":{"name":"lookup"}})")};
    auto encode=[&](const std::vector<Message>& messages){return tok.chat(messages,Effort::off,tools);};
    std::vector<Message> history{
        {"user","x"},
        {"assistant","","",{{"call-a","lookup",{{"id","12"}}}}},
        {"tool","ab result",{},{},"call-a"}
    };
    auto edited=history;edited[2].content="ac result";
    // Align the first changed *token*, not a character index, immediately
    // before the first sparse row. Synthetic 'ab' merge is intentionally
    // changed to two distinct tokens for the replacement.
    const auto initial=common(encode(history),encode(edited));
    check(initial<threshold-1,"fixture alignment");
    history[0].content.append(threshold-1-initial,'x');
    edited[0].content=history[0].content;
    auto old=encode(history),replacement=encode(edited);
    check(common(old,replacement)==threshold-1 && old[threshold-1]==270,"BPE-aligned edit boundary");
    auto pre=encode({history.front()});
    check(common(pre,old)==pre.size() && pre.size()<threshold-1,"tool generation template prefix");
    // Simulate a prior completed assistant tool-call request. The stop
    // token after </tool_call> was sampled but never materialized.
    auto close=std::find(old.begin()+pre.size(),old.end(),248059);
    check(close!=old.end() && close+1!=old.end() && tok.is_stop(*(close+1)),"tool stop boundary");
    Replay r;
    r.run(pre,Source::cold,0,0);
    r.materialize(old,std::size_t(close-old.begin()+1));
    const auto old_live=r.prefix.history.size();
    r.run(old,Source::live,old_live,old_live); // insert actual tool result

    // Result replacement is before the previous checkpoint: cold even
    // though most text is shared, and stale sparse pages must be ignored.
    r.run(replacement,Source::cold,threshold-1,0);

    // Tool result replacement followed by a generated assistant answer.
    // Raw generated 'a','b' are two IDs; the next chat template merges 'ab'.
    auto live=r.prefix.history;
    live.insert(live.end(),{'a','b',248046});
    r.materialize(live,live.size()-1);
    auto follow=edited;follow.push_back({"assistant","ab"});follow.push_back({"user","continue"});
    auto next=encode(follow);
    const auto p=r.prefix.checkpoint;
    check(common(r.prefix.history,next)==std::size_t(p),"assistant BPE merge did not change token boundary");
    r.run(next,Source::checkpoint,p,p);

    // Truncate to the earlier completed tool result; the previous checkpoint
    // is too late. Re-edit after rewind and exercise a second tool result
    // with a corresponding call in the actual assistant history.
    r.run(replacement,Source::cold,replacement.size(),0);
    auto second=edited;
    second.push_back({"assistant","","",{{"call-b","lookup",{{"id","13"}}}}});
    second.push_back({"tool","z",{},{},"call-b"});
    auto appended=encode(second);
    check(common(replacement,appended)==replacement.size(),"second tool template prefix");
    r.run(appended,Source::live,replacement.size(),replacement.size());

    // A replacement on the other side of the sparse boundary; no blind
    // reuse from common text or stale prior checkpoint.
    second.back().content="y";
    auto again=encode(second);
    const auto other=common(appended,again);
    check(other>=threshold,"second edit not on sparse side");
    r.run(again,Source::cold,other,0);
    // Rewind below the sparse threshold and cross it once more. Physical
    // old KV and completed pools remain in the reused allocation but are
    // not logically visible in the smaller restored history.
    r.run(pre,Source::cold,pre.size(),0);
    r.materialize(old,std::size_t(close-old.begin()+1));
    const auto resumed=r.prefix.history.size();
    r.run(old,Source::live,resumed,resumed);

    // Deliberately compare a same-length but wrong history to establish
    // that the differential does not merely check counts/array extents.
    auto wrong=old;wrong[threshold-1]='z';
    check(wrong[threshold-1]!=old[threshold-1],"negative control did not change token");
    r.cold.reset();r.cold.advance(wrong,wrong.size(),13);
    bool rejected=false;
    try {r.live.equivalent(r.cold,old);} catch (const std::runtime_error&) {rejected=true;}
    check(rejected,"differential accepted wrong history");
    // Fixed-ID prefix, not a complete chat: checkpoint exactly at the
    // dense boundary has three raw keys in its unfinished QSA pool. Let
    // the live lane commit the original final key, then restore and replace
    // that key to complete the first sparse group from the restored tail.
    const IDs dense_prefix(old.begin(),old.begin()+threshold-1);
    r.run(dense_prefix,Source::cold,dense_prefix.size(),0);
    r.materialize(old,threshold);
    const auto before=r.restored_probes;
    r.run(replacement,Source::checkpoint,threshold-1,threshold-1);
    check(r.restored_probes==before+1,"fixture missed direct partial-pool checkpoint probe");
    check(r.restored_probes>1,"fixture missed direct checkpoint recovery probes");
    std::cout<<"Qwen history edit: "<<r.verified<<" differential state boundaries, "<<r.native_probes<<" native next-row probes ("<<r.restored_probes<<" directly restored checkpoint); "
             <<"actual BPE/template, dense 2051 -> sparse 2052, live/checkpoint/cold, repeated edit\n";
}
}
int main() try { scenarios();return 0; }
catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
