// Standalone actual-shape synthetic Qwen4 execution test. This is not a
// real model or a CUDA numerical comparison. Its concrete reader executes
// original F32 and Q8_0 bytes through cpu_projection for a complete GDN
// layer; the independent oracle evaluates the same sparse fixture matrices
// exactly and composes the already tested state/HC primitives. For the full
// 40-layer order and split-state test, direct sparse projection avoids
// allocating/writing 40 model-size synthetic weight files.
#include "execution/qwen_cpu_forward.hpp"
#include "backends/cpu_projection.hpp"

#include <bit>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace ae;
using namespace ae::qwen;
constexpr std::size_t W=2048,R=8192,L=256,B=260,H=512,E=256,A=8;
constexpr std::size_t Q=12288,BA=64;
void check(bool ok,const char* reason) { if (!ok) throw std::runtime_error(reason); }

struct Fixture {
    Container owner;
    std::deque<Tensor> tensors; // Stable non-owning descriptors.
    CpuWeights model;
    CpuTensor tensor(std::string name,std::size_t cols,std::size_t channels=0,
                     bool experts=false,std::string type="F32") {
        Tensor t;
        t.name=std::move(name);t.type=std::move(type);t.dims={cols};
        if (channels) t.dims.push_back(channels);
        if (experts) t.dims.push_back(E);
        const auto row=cpu::projection_row_bytes(t.type,cols), matrix=row*(channels?channels:1);
        t.bytes=matrix*(experts?E:1);
        tensors.push_back(std::move(t));
        return {&owner,&tensors.back(),row,matrix};
    }
    CpuMixer mixer(std::string name,bool final=false) {
        return {tensor(name+".norm",R),tensor(name+".down",R,final?L:B),tensor(name+".up",L,R)};
    }
    CpuLayer layer(bool sparse) {
        CpuLayer l;
        l.sparse=sparse;
        const std::string p=sparse?"qsa":"gdn";
        l.attn=mixer(p+".attn");
        l.ffn=mixer(p+".ffn");
        if (sparse) {
            auto& a=l.attention;
            a={tensor(p+".q",W,8192),tensor(p+".k",W,512),tensor(p+".v",W,512),
               tensor(p+".qn",256),tensor(p+".kn",256),tensor(p+".iq",W,512),
               tensor(p+".ik",W,128),tensor(p+".iqn",128),tensor(p+".ikn",128)};
        } else {
            l.recurrent={tensor(p+".qkv",W,Q,false,"Q8_0"),tensor(p+".ba",W,BA),
                tensor(p+".conv",4*R),tensor(p+".decay",32),tensor(p+".bias",32),tensor(p+".norm",128)};
        }
        l.projection=tensor(p+".projection",4096,W);
        l.router=tensor(p+".router",W,E);
        l.shared_router=tensor(p+".shared_router",W,1);
        l.experts={tensor(p+".egate",W,H,true,"Q8_0"),tensor(p+".eup",W,H,true),
                   tensor(p+".edown",H,W,true)};
        l.shared={tensor(p+".sgate",W,H),tensor(p+".sup",W,H),tensor(p+".sdown",H,W)};
        return l;
    }
    explicit Fixture(unsigned context) {
        model.context=context;
        model.input=tensor("input",W,vocab);
        model.output=tensor("output",W,vocab);
        model.head=mixer("head",true);
        const auto recurrent=layer(false), sparse=layer(true);
        for (std::size_t id=0;id<blocks;++id) model.layers[id]=id%4==3?sparse:recurrent;
        model.ple={tensor("ple.table",128,1),tensor("ple.key",W,R),tensor("ple.value",W,W),
                   tensor("ple.nk",R),tensor("ple.nq",R),tensor("ple.nc",R),tensor("ple.conv",4*R)};
    }
};

// Deterministic sparse matrix with exactly one nonzero per output channel.
// This is valid F32 and, with scales chosen below, exact Q8_0 too.
struct Element { std::size_t column; float weight; };
Element entry(const Tensor& t,std::size_t j,std::optional<unsigned> id) {
    const auto cols=t.dims[0];
    const auto name=std::string_view(t.name);
    if (name.ends_with(".shared_router")) return {0,.25f};
    if (name.ends_with(".router"))
        // Positive mixer input selects experts 0..7; the different input
        // channels create different within-row ranks, and true tie cases
        // are exercised separately below.
        return {j<8 ? j : 0,j<8 ? 1.f : -4.f};
    const std::size_t salt=id?*id+13:5;
    const float weight=float(1+(j+salt)%5)*.125f;
    if (name.ends_with(".qkv") || name.ends_with(".ba")) return {(j*17+salt)%cols,j%11<6?weight:-weight};
    if (name.ends_with(".projection")) return {(j*7+salt)%cols,.125f};
    if (name.ends_with(".down") || name.ends_with(".up")) return {(j*31+salt)%cols,j%7<4?weight:-weight};
    if (name.ends_with(".edown") || name.ends_with(".sdown")) return {(j*13+salt)%cols,.125f};
    return {(j*7+salt)%cols,weight};
}
float scalar_weight(std::string_view name,std::size_t i) {
    if (name.ends_with(".decay")) return -.25f-float(i%5)*.0625f;
    if (name.ends_with(".bias")) return float(int(i%7)-3)*.0625f;
    if (name.ends_with(".conv")) return i%4==3?.75f:float(i%4+1)*.0625f;
    return .75f+float(i%8)*.0625f;
}

struct Call { std::string_view name; std::optional<unsigned> expert; std::size_t rows; };

// The direct mode evaluates all synthetic projections mathematically. The
// packed mode instead constructs original raw GGUF stripes and calls the
// actual CPU projection backend. Its buffers are small (<2 MiB), regardless
// of the real tensor extent. No fake future logits or zero-layer callbacks.
class Reader {
    bool packed_;
    Workers& workers_;
    std::vector<std::uint8_t> buffer_;
public:
    std::vector<Call> calls;
    explicit Reader(bool packed,Workers& workers):packed_(packed),workers_(workers) {}
    void project(const CpuTensor& view,std::size_t rows,std::span<const float> in,
                 std::span<float> out,std::optional<unsigned> expert={}) {
        check(bool(view),"missing fixture projection");
        const auto& t=*view.tensor;
        check(t.dims.size()==(expert?3:2),"invalid fixture expert descriptor");
        const auto cols=t.dims[0], channels=t.dims[1];
        check(in.size()==rows*cols && out.size()==rows*channels,"projection row/pitch mismatch");
        if (expert) check(*expert<E,"expert ID outside native bank");
        calls.push_back({t.name,expert,rows});
        if (!packed_) {
            for (std::size_t j=0;j<channels;++j) {
                const auto e=entry(t,j,expert);
                for (std::size_t r=0;r<rows;++r) out[r*channels+j]=in[r*cols+e.column]*e.weight;
            }
            return;
        }
        constexpr std::size_t stripe=64;
        const auto pitch=cpu::projection_row_bytes(t.type,cols);
        for (std::size_t first=0;first<channels;first+=stripe) {
            const auto count=std::min(stripe,std::size_t(channels)-first);
            buffer_.assign(count*pitch,0);
            for (std::size_t j=0;j<count;++j) {
                auto* p=buffer_.data()+j*pitch;
                const auto e=entry(t,first+j,expert);
                if (t.type=="Q8_0") {
                    // Each scale is exact binary16 0.125; all other codes
                    // zero. Only the selected channel's block is nonzero.
                    auto* block=p+(e.column/32)*34;
                    block[0]=0; block[1]=0x30;
                    block[2+e.column%32]=std::uint8_t(std::int8_t(e.weight*8));
                } else {
                    const auto bits=std::bit_cast<std::uint32_t>(e.weight);
                    for (unsigned k=0;k<4;++k) p[e.column*4+k]=std::uint8_t(bits>>(8*k));
                }
            }
            cpu::project_strided({t.type,cols,count,buffer_},rows,in,out.subspan(first),channels,&workers_);
        }
    }
    void vector(const CpuTensor& view,std::span<float> out) {
        check(bool(view) && view.tensor->dims.size()==1 && view.tensor->dims[0]==out.size(),
              "scalar weight shape mismatch");
        calls.push_back({view.tensor->name,{},out.size()});
        for (std::size_t j=0;j<out.size();++j) out[j]=scalar_weight(view.tensor->name,j);
    }
    void embed(const CpuTensor& view,std::span<const int> ids,std::span<float> out) {
        check(bool(view) && view.tensor->name=="input" && out.size()==ids.size()*W,"embedding broadcast input");
        calls.push_back({"embed",{},ids.size()});
        for (std::size_t r=0;r<ids.size();++r) for (std::size_t i=0;i<W;++i)
            out[r*W+i]=.2f+float((i+ids[r])%17)*.03125f;
    }
    void ple_rows(std::span<const int> history,std::size_t n,std::span<float> out) {
        check(n<=history.size() && out.size()==n*W,"PLE gather shape");
        calls.push_back({"ple_rows",{},n});
        for (std::size_t r=0;r<n;++r) for (std::size_t i=0;i<W;++i) {
            const auto pos=history.size()-n+r;
            auto seed=history[pos]+(pos?history[pos-1]:0)+(pos>1?history[pos-2]:0);
            out[r*W+i]=float((i+seed)%11)*.03125f;
        }
    }
};

struct Lane {
    CpuStateLayout layout;
    CpuWorkspaceLayout work;
    std::vector<float> backing, scratch;
    std::vector<std::size_t> slots;
    std::vector<int> ids;
    std::vector<cpu::QsaHostCandidate> candidates;
    CpuState state;
    Lane(unsigned context,unsigned window,unsigned threads=1,cpu::GqaHostMode mode=cpu::GqaHostMode::scalar):
        layout(context,window),work(layout,threads,mode),
        backing(layout.floats()),scratch(work.floats()),slots(work.slots()),ids(work.ids()),
        candidates(work.candidates()),state(layout,backing) {}
    CpuForwardScratch bind(std::size_t rows) { return work.bind(rows,scratch,slots,ids,candidates); }
};
void close(std::span<const float> a,std::span<const float> b,float tolerance,const char* reason) {
    check(a.size()==b.size(),reason);
    float maxerr=0;
    for (std::size_t i=0;i<a.size();++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]),"nonfinite synthetic forward");
        maxerr=std::max(maxerr,std::abs(a[i]-b[i]));
    }
    if (maxerr>tolerance) {
        std::cerr << reason << ": maximum " << maxerr << '\n';
        throw std::runtime_error(reason);
    }
}

void routes() {
    std::array<float,E> logits{};
    auto tied=cpu_forward_detail::route(logits);
    for (unsigned i=0;i<A;++i) check(tied[i].id==i && tied[i].weight==.125f,"router tie semantics");
    logits[250]=10;logits[17]=9;logits[42]=9;
    auto chosen=cpu_forward_detail::route(logits);
    check(chosen[0].id==250 && chosen[1].id==17 && chosen[2].id==42,"router score ordering");
    double mass=0;
    for (auto p:chosen) mass+=p.weight;
    check(std::abs(mass-1)<1e-6,"chosen softmax mass");
    logits[255]=std::numeric_limits<float>::quiet_NaN();
    bool rejected=false;
    try { cpu_forward_detail::route(logits); }
    catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"nonfinite route input accepted");
}

// Independent serial oracle for the expert branch. Each route evaluates
// the same sparse tensor with an independent group-of-one buffer, sorts
// logits in descending order and sums the original ranks then shared.
void serial_moe(Reader& reader,const CpuLayer& l,std::span<const float> x,std::size_t rows,
                std::span<float> out) {
    std::vector<float> scores(rows*E),shared_score(rows),gate(H),up(H),y(W);
    reader.project(l.router,rows,x,scores);
    reader.project(l.shared_router,rows,x,shared_score);
    auto sigmoid=[](float x) { return 1.f/(1.f+std::exp(-x)); };
    for (std::size_t r=0;r<rows;++r) {
        std::array<unsigned,E> sorted{};
        for (unsigned j=0;j<E;++j) sorted[j]=j;
        const auto raw=scores.data()+r*E;
        std::sort(sorted.begin(),sorted.end(),[&](unsigned a,unsigned b){
            return raw[a]==raw[b]?a<b:raw[a]>raw[b];
        });
        std::array<float,A> weights{};
        float mass=0;
        for (unsigned j=0;j<A;++j) { weights[j]=std::exp(raw[sorted[j]]-raw[sorted[0]]);mass+=weights[j]; }
        auto input=x.subspan(r*W,W);
        auto result=out.subspan(r*W,W);
        std::fill(result.begin(),result.end(),0.f);
        auto eval=[&](const auto& bank,std::optional<unsigned> id,float gain) {
            reader.project(bank[0],1,input,gate,id);reader.project(bank[1],1,input,up,id);
            for (std::size_t i=0;i<H;++i) gate[i]=(gate[i]*sigmoid(gate[i]))*up[i];
            reader.project(bank[2],1,gate,y,id);
            for (std::size_t i=0;i<W;++i) result[i]=std::fma(y[i],gain,result[i]);
        };
        for (unsigned j=0;j<A;++j) eval(l.experts,sorted[j],weights[j]/mass);
        eval(l.shared,{},sigmoid(shared_score[r]));
    }
}

// Independent stage composition for one GDN layer. Uses previously tested
// primitives but a direct projection oracle and serial expert reduction.
void serial_layer(Reader& reader,const CpuLayer& layer,CpuState& state,
                  CpuForwardScratch& w,std::size_t rows,Workers& workers,std::size_t id=0) {
    auto mix=[&](const CpuMixer& m) {
        auto gamma=w.norm_weights.first(R);
        reader.vector(m.norm,gamma); cpu::hc_norm(w.residual,gamma,w.norm);
        reader.project(m.down,rows,w.norm,w.low); cpu::hc_activate(w.low,B,w.packed);
        reader.project(m.up,rows,w.packed,w.gate); cpu::hc_combine(w.norm,w.gate,w.mix);
    };
    mix(layer.attn);
    const auto& g=layer.recurrent;
    reader.project(g.qkv_gate,rows,w.mix,w.attention_projection);
    reader.project(g.beta_alpha,rows,w.mix,w.attention_ba);
    std::vector<float> conv(R*4),decay(32),bias(32),norm(128);
    reader.vector(g.conv,conv);reader.vector(g.decay,decay);reader.vector(g.bias,bias);reader.vector(g.norm,norm);
    cpu::gdn_host_fused<32>(w.attention_projection,w.attention_ba,{conv,decay,bias,norm},
                            state.gdn(id),w.attention_result,w.norm,workers);
    reader.project(layer.projection,rows,w.attention_result,w.update);
    cpu::hc_inject(w.residual,w.update,w.low);
    mix(layer.ffn);
    serial_moe(reader,layer,w.mix,rows,w.update);
    cpu::hc_inject(w.residual,w.update,w.low);
}

void actual_layer(Workers& workers) {
    constexpr std::size_t rows=2;
    Fixture fixture(4);
    const auto& model=fixture.model;
    Lane actual(4,rows), expected(4,rows);
    auto a=actual.bind(rows), b=expected.bind(rows);
    std::array<int,rows> tokens{71,93};
    for (std::size_t i=0;i<a.residual.size();++i)
        a.residual[i]=.25f+float((i%R+i/R*5)%17)*.03125f;
    std::copy(a.residual.begin(),a.residual.end(),b.residual.begin());
    // A deliberately nonzero initial layer state exposes dropped history
    // and accidental overwrite of old recurrent cells.
    auto s=actual.state.gdn(0), t=expected.state.gdn(0);
    for (std::size_t j=0;j<s.history.size();++j) s.history[j]=float(int(j%11)-5)*.015625f;
    for (std::size_t j=0;j<s.matrix.size();++j) s.matrix[j]=float(int(j%19)-9)*.001f;
    std::copy(s.history.begin(),s.history.end(),t.history.begin());
    std::copy(s.matrix.begin(),s.matrix.end(),t.matrix.begin());
    Reader real(true,workers), oracle(false,workers);
    bool idle_rejected=false;
    try { cpu_forward_layer(real,model.layers[0],model.ple,actual.state,a,0,0,tokens,rows,workers); }
    catch (const std::invalid_argument&) { idle_rejected=true; }
    check(idle_rejected && real.calls.empty(),"idle layer executed without a pending tile");
    actual.state.begin(rows);expected.state.begin(rows);
    cpu_forward_layer(real,model.layers[0],model.ple,actual.state,a,0,0,tokens,rows,workers);
    serial_layer(oracle,model.layers[0],expected.state,b,rows,workers);
    close(a.residual,b.residual,2e-6f,"actual packed GDN/FFN layer differs from independent serial composition");
    close(s.history,t.history,2e-6f,"GDN convolution history differs");
    close(s.matrix,t.matrix,2e-6f,"GDN matrix differs");
    check(actual.state.position()==0,"single layer prematurely committed state");

    // Every expert projection is called once at most; at least one has
    // two rows. Compare compact execution to the independent route oracle
    // and assert the merge did not erase state or residual.
    std::map<std::pair<std::string,unsigned>,unsigned> seen;
    bool batched=false;
    for (auto call:real.calls) if (call.expert) {
        ++seen[{std::string(call.name),*call.expert}];
        batched|=call.rows==rows;
        check(call.rows<=rows,"expert bucket exceeds row budget");
    }
    check(seen.size()==A*3 && batched,"fixture failed to form shared expert bucket");
    check(!std::equal(a.route_ids.begin(),a.route_ids.begin()+A,a.route_ids.begin()+A),
          "fixture's equal expert set did not exercise cross-rank permutations");
    for (const auto& [key,n]:seen) check(n==1,"re-read expert within a tile");
    check(real.calls.front().name=="gdn.attn.norm" && real.calls.back().name=="gdn.sdown",
          "actual layer projection or commit ordering changed");
    std::cout<<"actual-shape GDN+HC+MoE packed F32/Q8_0 layer: "<<seen.size()/3
             <<" distinct experts, one read per projection, independent serial oracle passed\n";
}

// A second actual packed fixture exercises PLE-before-attention and the
// indexed QSA layer projection branch. Its initial two positions are dense,
// but the real index-key/query projections and raw index tail are required
// for such a context (the sparse attention primitive's long history is
// tested separately). Use the direct oracle for independent stage order.
void actual_ple_qsa(Workers& workers) {
    constexpr std::size_t rows=2;
    constexpr unsigned context=2052;
    Fixture fixture(context);
    const auto& model=fixture.model;
    Lane actual(context,rows), expected(context,rows);
    auto a=actual.bind(rows), b=expected.bind(rows);
    const std::array<int,rows> tokens{23,98};
    for (std::size_t j=0;j<a.residual.size();++j) a.residual[j]=.25f+float(j%19)*.03125f;
    std::copy(a.residual.begin(),a.residual.end(),b.residual.begin());
    Reader real(true,workers), oracle(false,workers);
    actual.state.begin(rows);expected.state.begin(rows);
    cpu_forward_layer(real,model.layers[1],model.ple,actual.state,a,1,0,tokens,rows,workers);
    // PLE reference composition uses independent scratch panels, then the
    // earlier serial GDN oracle. These must be ordered before HC mixer.
    std::vector<float> table(rows*W), key(rows*R), value(rows*W), nk(R), nq(R), nc(R), conv(4*R);
    oracle.ple_rows(tokens,rows,table);
    oracle.project(model.ple.key,rows,table,key);oracle.project(model.ple.value,rows,table,value);
    oracle.vector(model.ple.norm_key,nk);oracle.vector(model.ple.norm_query,nq);
    oracle.vector(model.ple.norm_conv,nc);oracle.vector(model.ple.conv,conv);
    cpu::apply_ple({W,4},0,rows,b.residual,key,value,{nk,nq,nc,conv},expected.state.ple());
    serial_layer(oracle,model.layers[1],expected.state,b,rows,workers,1);
    close(a.residual,b.residual,2e-6f,"PLE + GDN layer order");
    close(actual.state.ple(),expected.state.ple(),2e-6f,"packed PLE raw ring differs");
    check(real.calls.front().name=="ple_rows","PLE happened after HC instead of before layer 1");

    // Independently compose the QSA layer, retaining per-row queries/gates
    // and raw index keys, then project and inject, before serial MoE.
    cpu_forward_layer(real,model.layers[3],model.ple,actual.state,a,3,0,tokens,rows,workers);
    const auto& layer=model.layers[3];
    auto mix=[&](const CpuMixer& m) {
        auto gamma=b.norm_weights.first(R);
        oracle.vector(m.norm,gamma); cpu::hc_norm(b.residual,gamma,b.norm);
        oracle.project(m.down,rows,b.norm,b.low); cpu::hc_activate(b.low,B,b.packed);
        oracle.project(m.up,rows,b.packed,b.gate); cpu::hc_combine(b.norm,b.gate,b.mix);
    };
    mix(layer.attn);
    const auto& p=layer.attention;
    std::vector<float> q(rows*8192),k(rows*512),v(rows*512),iq(rows*512),ik(rows*128);
    std::vector<float> qn(256),kn(256),iqn(128),ikn(128);
    oracle.project(p.q,rows,b.mix,q);oracle.project(p.k,rows,b.mix,k);oracle.project(p.v,rows,b.mix,v);
    oracle.project(p.iq,rows,b.mix,iq);oracle.project(p.ik,rows,b.mix,ik);
    oracle.vector(p.qnorm,qn);oracle.vector(p.knorm,kn);oracle.vector(p.inq,iqn);oracle.vector(p.ink,ikn);
    auto kv=expected.state.kv(3);
    cpu::QwenQsaState qsa{kv.keys,kv.values,expected.state.index(3),0};
    cpu::qwen_qsa(qsa,{q,k,v,iq,ik},{qn,kn,iqn,ikn},b.attention_result,
                  {b.qsa_query,b.qsa_tail,b.qsa_selected,b.qsa_candidates,b.qsa_attention});
    oracle.project(layer.projection,rows,b.attention_result,b.update);
    cpu::hc_inject(b.residual,b.update,b.low);
    mix(layer.ffn);serial_moe(oracle,layer,b.mix,rows,b.update);
    cpu::hc_inject(b.residual,b.update,b.low);
    close(a.residual,b.residual,2e-6f,"packed QSA layer differs from direct serial composition");
    auto actual_kv=actual.state.kv(3);
    close(actual_kv.keys.first(rows*512),kv.keys.first(rows*512),2e-6f,"QSA packed key differs");
    close(actual_kv.values.first(rows*512),kv.values.first(rows*512),2e-6f,"QSA packed value differs");
    const auto tail=actual.state.index(3).tail.first(rows*128);
    close(tail,qsa.index.tail.first(rows*128),2e-6f,"QSA projected raw index tail differs");
    check(std::any_of(tail.begin(),tail.end(),[](float x){return x!=0;}),"fixture did not populate index tail");
    check(actual.state.position()==0,"partial layer work published index cursor");
    std::cout<<"actual-shape packed PLE and indexed QSA projection branches passed; "
                "nonzero raw index tail matches direct oracle\n";
}


void full_synthetic(Workers& workers,cpu::GqaHostMode mode=cpu::GqaHostMode::scalar) {
    constexpr unsigned context=4,window=3;
    Fixture fixture(context);
    Lane chunked(context,window,workers.size(),mode), cold(context,window);
    Reader a(false,workers), b(false,workers);
    const std::array<int,3> ids{71,93,11};
    auto work=chunked.bind(2);
    auto empty=cpu_forward(a,fixture.model,chunked.state,work,workers,std::span(ids).first(2),2,false);
    check(empty.empty() && chunked.state.position()==2,"prefill state/head contract");
    check(std::count_if(a.calls.begin(),a.calls.end(),[](auto c){return c.name=="ple_rows";})==1,
          "PLE not exactly once before layer one");
    check(std::none_of(a.calls.begin(),a.calls.end(),[](auto c){return c.name=="output";}),
          "unneeded logits projected");
    work=chunked.bind(1);
    auto logits=cpu_forward(a,fixture.model,chunked.state,work,workers,ids,1,true);
    check(logits.size()==vocab && chunked.state.position()==3,"last-token readout contract");
    auto other=cold.bind(3);
    auto cold_logits=cpu_forward(b,fixture.model,cold.state,other,workers,ids,3,true);
    close(logits,cold_logits,0.f,"full synthetic chunked-vs-cold logits differ");
    for (std::size_t layer=0;layer<blocks;++layer) {
        if (layer%4==3) {
            auto a=chunked.state.kv(layer), b=cold.state.kv(layer);
            close(a.keys.first(3*512),b.keys.first(3*512),0.f,"QSA committed key differs");
            close(a.values.first(3*512),b.values.first(3*512),0.f,"QSA committed value differs");
        } else {
            auto a=chunked.state.gdn(layer), b=cold.state.gdn(layer);
            close(a.history,b.history,0.f,"full synthetic history differs");
            close(a.matrix,b.matrix,0.f,"full synthetic recurrence differs");
        }
    }
    close(chunked.state.ple(),cold.state.ple(),0.f,"full synthetic PLE ring differs");
    // Cancellation after some real layer work must invalidate the entire
    // private lane rather than exposing its previous cursor. Never commit
    // a partial tile or retain a half-mutated recurrence as a live prefix.
    const std::array<int,4> next{71,93,11,8};
    unsigned polls=0;
    bool cancelled=false;
    try {
        cpu_forward(a,fixture.model,chunked.state,work,workers,next,1,false,
                    cpu::detail::gdn_step_reference,{},[&]{return ++polls>=5;});
    } catch (const CpuForwardCancelled&) { cancelled=true; }
    check(cancelled && chunked.state.position()==0,"cancelled forward committed partial state");
    const auto zero=chunked.state.gdn(0);
    check(std::all_of(zero.history.begin(),zero.history.end(),[](float x){return x==0;}) &&
          std::all_of(zero.matrix.begin(),zero.matrix.end(),[](float x){return x==0;}),
          "cancelled forward did not reset recurrence");
    const auto before_invalid=a.calls.size();
    const std::array<int,1> invalid{-1};
    bool rejected=false;
    try { cpu_forward(a,fixture.model,chunked.state,work,workers,invalid,1,false); }
    catch (const std::invalid_argument&) { rejected=true; }
    check(rejected && a.calls.size()==before_invalid && chunked.state.position()==0,
          "invalid token reached reader or published a cursor");
    std::cout<<"full 40-layer synthetic sparse-projection backbone: chunked/cold all layer states and final logits exactly matched; cancel/invalid input reset passed\n";
}
} // namespace

int main() try {
    Workers workers(2);
    routes();
    actual_layer(workers);
    actual_ple_qsa(workers);
    full_synthetic(workers);
    for (auto mode:{cpu::GqaHostMode::shared4,cpu::GqaHostMode::shared8})
        if (cpu::gqa_host_available(cpu::qwen_qsa_shape,mode)) full_synthetic(workers,mode);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
