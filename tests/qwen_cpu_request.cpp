#include "execution/qwen_cpu_request.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ae::qwen;
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("unsupported CPU request was accepted");
}
std::string utf8(unsigned cp) {
    if (cp<128) return std::string(1,char(cp));
    return {char(0xc0|(cp>>6)),char(0x80|(cp&63))};
}
Tokenizer fixture_tokenizer() {
    // Synthetic, byte-complete vocabulary with Qwen control-token slots.
    // No model data; only validates the actual shared tokenizer/controller.
    std::vector<std::string> pieces(vocab),types(vocab,"3");
    unsigned spare=256;
    for (unsigned b=0;b<256;++b) {
        const bool printable=(b>=33 && b<=126)||(b>=161 && b<=172)||b>=174;
        pieces[b]=utf8(printable?b:spare++); types[b]="1";
    }
    for (int i=256;i<vocab;++i) pieces[i]="<unused-"+std::to_string(i)+">";
    pieces[256]="<|endoftext|>"; pieces[257]="<|im_start|>"; pieces[258]="<|im_end|>";
    pieces[259]="<think>"; pieces[260]="</think>"; pieces[261]="<tool_call>"; pieces[262]="</tool_call>";
    pieces[248053]="<|vision_start|>"; pieces[248054]="<|vision_end|>"; pieces[248056]="<|image_pad|>";
    return Tokenizer("qwen4",std::move(pieces),std::move(types),{});
}
struct FixtureForward {
    std::vector<int> materialized;
    std::vector<float> logits=std::vector<float>(vocab,-std::numeric_limits<float>::infinity());
    unsigned resets=0,calls=0,outputs=0,throw_at=0,cancel_at=0;
    bool wrong_extent=false;
    void reset() noexcept { materialized.clear(); ++resets; calls=outputs=0; }
    std::span<const float> run(std::span<const int> prefix,std::size_t rows,bool want,const auto& cancelled) {
        ++calls;
        check(prefix.size()==materialized.size()+rows &&
              std::equal(materialized.begin(),materialized.end(),prefix.begin()),"forward received wrong or future input prefix");
        materialized.assign(prefix.begin(),prefix.end());
        if (throw_at==calls) throw std::runtime_error("synthetic projection failure");
        if (cancel_at==calls || (cancelled && cancelled())) throw CpuForwardCancelled();
        if (!want) return {};
        std::fill(logits.begin(),logits.end(),-std::numeric_limits<float>::infinity());
        const int token=outputs==2 ? 258 : int('a'+outputs);
        ++outputs;
        logits[token]=1.f;
        return wrong_extent ? std::span<const float>(logits).first(1) : std::span<const float>(logits);
    }
};
}
int main() try {
    auto tok=fixture_tokenizer();
    FixtureForward f;
    auto reset=[&]() noexcept { f.reset(); };
    auto forward=[&](auto ids,auto rows,bool want,const auto& cancelled){return f.run(ids,rows,want,cancelled);};
    Request r; r.ids={1,2,3,4,5};r.max_tokens=5;
    std::string emitted;
    std::vector<std::size_t> progress;
    Callbacks cb; cb.emit=[&](auto s){emitted+=s;};
    cb.on_prefill=[&](auto total,auto cached,auto done){check(total==5 && !cached,"invalid CPU prefill accounting");progress.push_back(done);};
    auto out=cpu_cold_text(tok,r,16,2,cb,forward,reset);
    check(out.generated==std::vector<int>{'a','b',258} && out.reason=="stop" && out.cached_tokens==0 &&
          emitted=="ab" && progress==std::vector<std::size_t>{0,2,4,5},"cold prompt/stop/emit semantics");
    check(f.materialized==std::vector<int>{1,2,3,4,5,'a','b'} && f.calls==5 && f.resets==1,
          "stop token consumed or wrong prefill tiles");
    // Repeated same request starts cold; length does not consume last output.
    emitted.clear(); progress.clear();r.max_tokens=1;
    out=cpu_cold_text(tok,r,16,2,cb,forward,reset);
    check(out.generated==std::vector<int>{'a'} && out.reason=="length" && f.materialized==r.ids &&
          f.calls==3 && f.resets==2 && emitted=="a","length completion consumed extra token or reused state");
    // Cancel after data is emitted and before the next forward. No hidden state.
    r.max_tokens=4; emitted.clear(); cb.cancelled=[&]{return !emitted.empty();};
    out=cpu_cold_text(tok,r,16,2,cb,forward,reset);
    check(out.generated==std::vector<int>{'a'} && out.reason=="cancelled" && f.materialized.empty(),"post-emit cancellation retained state");
    cb.cancelled={}; f.cancel_at=2;
    out=cpu_cold_text(tok,r,16,2,cb,forward,reset);
    check(out.generated.empty() && out.reason=="cancelled" && f.materialized.empty(),"prefill cancellation retained partial state");
    f.cancel_at=0; f.throw_at=2;
    bool threw=false;
    try { (void)cpu_cold_text(tok,r,16,2,cb,forward,reset); } catch (const std::runtime_error&) {threw=true;}
    check(threw && f.materialized.empty(),"failure did not retire private CPU state");
    f.throw_at=0; f.wrong_extent=true; threw=false;
    try { (void)cpu_cold_text(tok,r,16,2,cb,forward,reset); } catch (const std::logic_error&) {threw=true;}
    check(threw && f.materialized.empty(),"malformed logits were accepted");
    f.wrong_extent=false;
    // Invalid requests must fail before resetting/materializing any state.
    const auto before=f.resets;
    auto bad=r;bad.mtp=1;rejects([&]{cpu_cold_text(tok,bad,16,2,cb,forward,reset);});
    bad=r;bad.prefix_cache=true;rejects([&]{cpu_cold_text(tok,bad,16,2,cb,forward,reset);});
    bad=r;bad.max_tokens=12;rejects([&]{cpu_cold_text(tok,bad,16,2,cb,forward,reset);});
    bad=r;bad.ids[0]=vocab;rejects([&]{cpu_cold_text(tok,bad,16,2,cb,forward,reset);});
    bad=r;bad.ids.clear();bad.prompt=std::string(17,'x');
    rejects([&]{cpu_cold_text(tok,bad,16,2,cb,forward,reset,16);});
    check(f.resets==before,"invalid request disturbed state");
    std::cout<<"Cold CPU request, token boundaries, sampling, stop/length/cancel/failure passed\n";
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
