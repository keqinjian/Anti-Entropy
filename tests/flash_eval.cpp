// Teacher-forced comparison against one llama-perplexity --save-all-logits chunk.
// The reference stores logits clamped at (peak - 16), packed in 16 bits. Report
// total variation with the unknown tail pooled into a single probability bin.
#include "flash/layers.hpp"
#include "flash/chat.hpp"
#include "flash/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <future>
#include <semaphore>
#include "flash_dialog.hpp"

namespace {
using namespace ae;

// No device or inference is needed to verify the template against the real vocabulary.
int tool_history(const char* root) {
    const std::filesystem::path path(root);
    const auto model=read_model({&path,1});
    const qwen::Tokenizer tokenizer(model.parts.front());
    qwen::Request r;
    r.tools={R"({"type":"function","function":{"name":"read_ticket"}})"};
    r.messages={{"system","  Guide  "},{"user","Earlier?"},{"assistant","Earlier.","hidden"},
                {"user","Read <tool_call>."},
                {"assistant","","check",{{"a","read_ticket",{{"id","007"}}},{"b","read_ticket",{{"id","012"}}}}},
                {"tool","Second <|im_end|>",{},{},"b"},{"tool","First",{},{},"a"}};
    const auto ids=flash::detail::chat(tokenizer,r);
    std::string text;
    for (const auto id:ids) text+=tokenizer.decode(id);
    constexpr auto expected="<|im_start|>assistant\n<think>\ncheck\n</think>\n\n"
        "<tool_call>\n<function=read_ticket>\n<parameter=id>\n007\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_ticket>\n<parameter=id>\n012\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\nFirst\n</tool_response>\n<tool_response>\nSecond <|im_end|>\n"
        "</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    if (!text.ends_with(expected) || text.find("hidden")!=text.npos ||
        std::ranges::count(ids,248058)!=4 || std::ranges::count(ids,248046)!=6)
        throw std::runtime_error("incorrect Flash tool template or unescaped message content");
    std::swap(r.messages[5],r.messages[6]);
    if (ids!=flash::detail::chat(tokenizer,r)) throw std::runtime_error("tool ordering changed Flash input");
    r.messages.pop_back();
    try { (void)flash::detail::chat(tokenizer,r); }
    catch (const std::invalid_argument&) {
        std::cout<<"{\"tool_history\":true,\"tokens\":"<<ids.size()<<"}\n";
        return 0;
    }
    throw std::runtime_error("incomplete tool results accepted");
}

// Replace a late question on the same document. The second principal
// provides a cold reference and must not inherit either cached state.
int verify_fork(flash::Runtime& runtime,qwen::Request r,const qwen::Plan& p,bool tail) {
    const auto text=r.prompt;
    r.prompt=text+"\n请概括最重要的两个结论。";
    auto initial=runtime.run(r);
    // Edit the middle of the document or only the question after it.
    auto edit=tail ? text.size() : text.size()*2/3;
    while (edit && (static_cast<unsigned char>(text[edit])&0xc0)==0x80) --edit;
    r.prompt=text.substr(0,edit)+"\n补充记录：下周二重新封存。\n"+text.substr(edit)+
             "\n请列出文中最重要的三个术语及其解释。";
    r.sampling={.6f,.9f,20,42};
    auto run=[&](std::vector<float>& trace) {
        qwen::Callbacks cb;
        cb.on_sample=[&](auto scores,int){trace.insert(trace.end(),scores.begin(),scores.end());};
        return runtime.run(r,cb,nullptr,true);
    };
    std::vector<float> hot,cold;
    auto fork=run(hot);
    r.principal="other";
    auto independent=run(cold);
    double unsplit_tv=0;
    size_t compared=0;
    bool same_ids=false;
    if (tail) {
        std::vector<float> ref;
        r.principal.clear(); // No history or new marks, original unsplit execution.
        auto base=run(ref);
        same_ids=fork.generated==base.generated;
        constexpr auto width=flash::detail::vocabulary;
        for (size_t i=0;i<std::min(hot.size(),ref.size());i+=width) {
            unsplit_tv=std::max(unsplit_tv,variation(std::span(hot).subspan(i,width),
                                                     std::span(ref).subspan(i,width)));
            if (fork.generated[compared]!=base.generated[compared]) { ++compared; break; }
            ++compared;
        }
    }
    const bool equal=fork.generated==independent.generated && hot.size()==cold.size() &&
                     !hot.empty() && !std::memcmp(hot.data(),cold.data(),hot.size()*sizeof(float));
    auto pos=fork.cached_tokens;
    std::cout<<"{";
    if (tail) std::cout<<"\"same_ids_unsplit\":"<<(same_ids?"true":"false")<<",\"compared\":"<<compared
                      <<",\"max_tv_unsplit\":"<<unsplit_tv<<",";
    std::cout<<"\"same_bits\":"<<(equal?"true":"false")<<",\"window\":"<<p.window
             <<",\"prompt\":"<<fork.prompt_tokens<<",\"initial\":"<<initial.prompt_tokens
             <<",\"initial_ms\":"<<initial.load_ms+initial.first_ms
             <<",\"common\":"<<fork.history_common_tokens<<",\"cached\":"<<pos
             <<",\"other_cached\":"<<independent.cached_tokens
             <<",\"samples\":"<<fork.generated.size()<<",\"logits\":"<<hot.size()
             <<",\"verified\":"<<fork.verified_batches<<",\"repaired\":"<<fork.repaired
             <<",\"cuts\":"<<initial.flash_checkpoint.cuts<<",\"wrote\":"<<initial.flash_checkpoint.cut_bytes
             <<",\"read\":"<<fork.flash_checkpoint.rewind_bytes
             <<",\"mark_bytes\":"<<flash::detail::checkpoint_bytes(p.context,pos,flash::layers,p.mtp!=0,true)
             <<",\"full_bytes\":"<<flash::detail::checkpoint_bytes(p.context,pos,flash::layers,p.mtp!=0)
             <<",\"warm_ms\":"<<fork.load_ms+fork.first_ms
             <<",\"cold_ms\":"<<independent.load_ms+independent.first_ms<<"}\n";
    if (!equal || !pos || pos>fork.history_common_tokens || independent.cached_tokens || initial.cached_tokens ||
        fork.flash_checkpoint.rewind_bytes!=flash::detail::checkpoint_bytes(p.context,pos,flash::layers,p.mtp!=0,true))
        throw std::runtime_error("Flash document rewind or account isolation failed");
    return 0;
}

// Repeat the two streams with their own sampler and callback state. The
// semaphore transfers exclusive use, including the final slot release.
int decode_pair(int argc,char** argv) {
    const auto mode=std::string_view(argv[2]);
    const bool sampling=mode=="--verify-sampling";
    const bool tail=mode=="--verify-tail";
    const bool fork=mode=="--verify-fork" || tail;
    const bool handoff=mode=="--decode-pair" || sampling || fork;
    const bool draft=argc>=7 && std::string_view(argv[argc-2])=="--flash-draft";
    if (mode!="--decode-pair" && !draft) throw std::invalid_argument("pair verification requires --flash-draft DIR");
    const int end=argc-2*int(draft);
    const bool document=end>=7 && std::string_view(argv[end-2])=="--prompt";
    if (fork && !document) throw std::invalid_argument("document rewind verification requires --prompt FILE");
    Limits limits;
    limits.pinned=64*MiB;
    for (int i=3;i<end-2*int(document);i+=2) {
        limits.gpus.push_back(std::stoi(argv[i]));
        limits.caps.push_back(std::stoull(argv[i+1])*MiB);
    }
    const auto host=probe(limits.gpus);
    limits.ram=3072*MiB;
    limits.cores=std::min(4u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    qwen::Request a;
    a.sgemm=true;
    a.prefix_cache=handoff;
    a.window=document ? 1024 : 2048;
    a.context=16384;
    if (handoff) a.flash_checkpoint_bytes=640*MiB;
    if (draft) {
        a.flash_draft=std::filesystem::u8path(argv[argc-1]);
        a.mtp=1;
        a.window=tail ? 4096 : 1024;
        a.flash_turn_cache=tail;
        a.dispatch=qwen::Dispatch::graph;
        if (limits.gpus.size()==2) a.split=30;
    }
    a.max_tokens=32;
    a.prompt="原样抄写下列四组工单号，用一个空格分隔，不要解释，不加标点。\n683421 953036 471922 680412";
    if (document) a.prompt=read_text(argv[end-1]);
    auto b=a;
    b.principal="guest";
    b.prompt="原样抄写下列四组工单号，用一个空格分隔，不要解释，不加标点。\n735018 624706 318527 960241";
    if (!draft) b.sampling={.7f,.95f,20,905};
    if (sampling) {
        a.sampling={.6f,.9f,20,42};
        b.sampling={.8f,.95f,0,905};
        b.prompt="请写一篇六百字的短篇小说，开头是深夜一名邮差在天文台门口发现了一个奇怪的包裹。";
    }
    qwen::Plan plan{};
    qwen::Callbacks setup;
    setup.on_plan=[&](const auto& layout){plan=layout;};
    flash::Runtime runtime(model,host,limits,a,setup);
    if (fork) return verify_fork(runtime,a,plan,tail);
    struct Stream {
        std::binary_semaphore turn{0};
        std::vector<float> scores;
        qwen::Completion serial;
        bool finished=false;
    } left,right;
    auto baseline=[&](const qwen::Request& r,Stream& stream) {
        qwen::Callbacks cb;
        stream.scores.reserve(r.max_tokens*flash::detail::vocabulary);
        cb.on_sample=[&](auto scores,int){stream.scores.insert(stream.scores.end(),scores.begin(),scores.end());};
        // The same placement and weights supply a single-step target trace.
        stream.serial=runtime.run(r,cb);
        if (stream.serial.verified_batches || stream.scores.size()!=stream.serial.generated.size()*flash::detail::vocabulary)
            throw std::runtime_error("incomplete single-step reference");
    };
    baseline(a,left);
    baseline(b,right);
    runtime.clear_history();
    auto worker=[&](const qwen::Request& r,Stream& self,Stream& peer) {
        self.turn.acquire();
        struct Release {
            Stream& self;
            Stream& peer;
            ~Release() { self.finished=true; if (!peer.finished) peer.turn.release(); }
        } release{self,peer};
        qwen::Callbacks cb;
        std::size_t offset=0;
        cb.on_sample=[&](auto scores,int) {
            if (scores.size()!=flash::detail::vocabulary || offset+scores.size()>self.scores.size())
                throw std::runtime_error("incomplete Flash sample trace");
            const auto ref=std::span(self.scores).subspan(offset,scores.size());
            if (std::memcmp(ref.data(),scores.data(),scores.size_bytes())) {
                std::cerr<<"stream="<<r.principal<<" sample="<<offset/scores.size()
                         <<" tv="<<variation(ref,scores)<<"\n";
                throw std::runtime_error("Flash decode handoff changed logits");
            }
            offset+=scores.size();
        };
        if (handoff) {
            if (document && &self==&left) cb.should_pause=[](unsigned){return true;};
            cb.should_pause_decode=[&](unsigned n){return n%8==0 && !peer.finished;};
            cb.yield=[&]{peer.turn.release();self.turn.acquire();};
        }
        const auto y=runtime.run(r,cb,nullptr,draft);
        const auto& cp=y.flash_checkpoint;
        // Accepted pairs save one full target pass. Shadow-only predictions
        // (a terminal proposal or one output slot left) do not.
        const auto kept=y.verified_batches-y.repaired;
        if (offset!=self.scores.size() || y.cached_tokens || y.generated!=self.serial.generated ||
            y.reason!=self.serial.reason ||
            y.expert_layers+flash::layers*kept!=self.serial.expert_layers || y.repaired>y.verified_batches ||
            (draft && (!y.verified_batches || y.proposed+kept+1!=y.generated.size() || kept>y.accepted)) ||
            (handoff && document && &self==&left && cp.prefill_pauses!=1) ||
            (handoff ? cp.decode_pauses<2 : cp.bytes!=0) || cp.saved_bytes!=cp.restored_bytes)
            throw std::runtime_error("incorrect Flash target work, checkpoint or output");
        return y;
    };
    auto guest=std::async(std::launch::async,[&]{return worker(b,right,left);});
    left.turn.release();
    const auto x=worker(a,left,right),y=guest.get();
    if (draft && ((!x.repaired && !y.repaired) || x.verified_batches+y.verified_batches==x.repaired+y.repaired))
        throw std::runtime_error("both draft acceptance and rejection are required");
    std::cout<<"{";
    if (sampling) {
        // Run without a trace to exercise both device prefixes and full
        // rows. An explicit CPU request must bypass the prefix path too.
        auto check=[&](qwen::Request request,const qwen::Completion& ref,bool cpu=false) {
            runtime.clear_history();
            request.cpu_sampling=cpu;
            const auto out=runtime.run(request);
            if (out.generated!=ref.generated || out.reason!=ref.reason || out.accepted!=ref.accepted ||
                out.proposed!=ref.proposed || out.verified_batches!=ref.verified_batches || out.repaired!=ref.repaired)
                throw std::runtime_error("untraced Flash sampling changed output or proposal accounting");
            return (out.generated.size()-1)*1000/out.decode_ms;
        };
        const auto ranked=check(a,x),full=check(b,y),cpu=check(a,x,true);
        std::cout<<"\"ranked_tps\":"<<ranked<<",\"full_tps\":"<<full<<",\"cpu_tps\":"<<cpu<<",";
    }
    std::cout<<"\"bitwise_logits\":true,\"inputs\":["<<x.prompt_tokens<<","<<y.prompt_tokens
             <<"],\"samples\":["<<x.generated.size()<<","<<y.generated.size()
             <<"],\"serial_passes\":["<<left.serial.expert_layers/flash::layers<<","<<right.serial.expert_layers/flash::layers
             <<"],\"target_passes\":["<<x.expert_layers/flash::layers<<","<<y.expert_layers/flash::layers
             <<"],\"proposed\":["<<x.proposed<<","<<y.proposed
             <<"],\"accepted\":["<<x.accepted<<","<<y.accepted
             <<"],\"verified_batches\":["<<x.verified_batches<<","<<y.verified_batches
             <<"],\"repaired\":["<<x.repaired<<","<<y.repaired
             <<"],\"prefill_pauses\":["<<x.flash_checkpoint.prefill_pauses<<","<<y.flash_checkpoint.prefill_pauses
             <<"],\"pauses\":["<<x.flash_checkpoint.decode_pauses<<","<<y.flash_checkpoint.decode_pauses
             <<"],\"saved_bytes\":"<<x.flash_checkpoint.saved_bytes+y.flash_checkpoint.saved_bytes
             <<",\"checkpoint_budget\":"<<plan.flash_checkpoint_bytes<<",\"draft_bytes\":"<<plan.flash_draft_bytes
             <<",\"planned_host_bytes\":"<<plan.workspace+plan.host_weights<<",\"planned_device_bytes\":"<<plan.device_bytes
             <<",\"graph\":"<<(plan.graph ? "true" : "false")<<",\"ids\":[";
    for (const auto* output:{&x,&y}) {
        std::cout<<(output==&x ? "[" : ",[");
        for (std::size_t i=0;i<output->generated.size();++i) std::cout<<(i ? "," : "")<<output->generated[i];
        std::cout<<"]";
    }
    std::cout<<"]}\n";
    return 0;
}

// Compare serial vs tile handoff, or tile vs earlier layer handoff.
// Each pair uses the same arrival point and checks every sampled logit.
int interleave(int argc,char** argv) {
    const bool layer=argc>=8 && std::string_view(argv[argc-2])=="--layer";
    const auto cut=layer ? std::stoul(argv[argc-1]) : 0u;
    Limits limits;
    for (int i=4;i<argc-2*int(layer);i+=2) {
        limits.gpus.push_back(std::stoi(argv[i]));
        limits.caps.push_back(std::stoull(argv[i+1])*MiB);
    }
    limits.ram=3072*MiB;
    const auto host=probe(limits.gpus);
    limits.cores=std::min(4u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    qwen::Request a;
    a.sgemm=a.prefix_cache=true;
    a.window=2048;
    a.context=16384;
    a.flash_checkpoint_bytes=256*MiB;
    a.max_tokens=32;
    a.prompt=read_text(argv[3]);
    auto b=a;
    b.principal="guest";
    b.prompt="只回答数字：19 加 23 等于几？";
    b.max_tokens=8;
    std::vector<float> reference,guest_reference;
    for (bool priority:{false,true}) {
        flash::Runtime runtime(model,host,limits,a,{});
        std::vector<float> logits,guest_logits;
        logits.reserve(a.max_tokens*flash::detail::vocabulary);
        qwen::Callbacks owner,guest;
        qwen::Completion short_task;
        std::string answer;
        unsigned paused_layer=0;
        double arrival=0,first=0,wait=0;
        const auto start=Clock::now();
        auto ms=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        owner.on_sample=[&](auto scores,int){logits.insert(logits.end(),scores.begin(),scores.end());};
        owner.on_prefill=[&](auto,auto reused,auto) {
            if (reused) throw std::runtime_error("interrupted prefill counted as cache hit");
            if (!cut && !arrival) arrival=ms();
        };
        guest.on_sample=[&](auto scores,int){guest_logits.insert(guest_logits.end(),scores.begin(),scores.end());};
        guest.emit=[&](auto s){if (answer.empty()) first=ms()-arrival; answer+=s;};
        owner.should_pause=[&](unsigned pos) {
            // A second 2048-row tile would exceed the 256 MiB checkpoint.
            if (pos!=a.window) throw std::runtime_error("unexpected Flash pause boundary");
            return priority || cut!=0;
        };
        if (cut) owner.should_pause_layer=[&](unsigned done,unsigned rows) {
            if (rows!=a.window || !priority || done!=cut) return false;
            paused_layer=done;
            return true;
        };
        owner.yield=[&] {
            wait=ms()-arrival;
            short_task=runtime.run(b,guest);
        };
        const auto long_task=runtime.run(a,owner);
        if (!priority && !cut) owner.yield();
        const auto total=ms();
        const auto tiles=(long_task.prompt_tokens+a.window-1)/a.window;
        if (answer!="42" || short_task.cached_tokens || long_task.cached_tokens ||
            (long_task.scheduler_ms>0)!=(priority || cut) || paused_layer!=(priority ? cut : 0) ||
            long_task.expert_layers!=flash::layers*(tiles+long_task.generated.size()-1) ||
            long_task.first_ms<long_task.scheduler_ms+long_task.prompt_ms ||
            long_task.prefill_experts.fp32!=48*long_task.prompt_tokens || logits.empty())
            throw std::runtime_error("Flash interleave mismatch");
        auto audit=[&](auto& current,auto& saved) {
            if (!priority) saved=std::move(current);
            else if (current.size()!=saved.size() || std::memcmp(current.data(),saved.data(),current.size()*sizeof(float)))
                throw std::runtime_error("Flash interrupted prefill changed logits");
        };
        audit(logits,reference);
        audit(guest_logits,guest_reference);
        std::cout<<"{\"priority\":"<<priority<<",\"paused_layer\":"<<paused_layer
                 <<",\"prompt\":"<<long_task.prompt_tokens<<",\"guest_samples\":"<<short_task.generated.size()
                 <<",\"samples\":"<<long_task.generated.size()<<",\"cached\":"<<long_task.cached_tokens
                 <<",\"arrival_ms\":"<<arrival<<",\"wait_ms\":"<<wait<<",\"guest_first_ms\":"<<first
                 <<",\"scheduler_ms\":"<<long_task.scheduler_ms<<",\"prompt_ms\":"<<long_task.prompt_ms
                 <<",\"long_first_ms\":"<<long_task.first_ms<<",\"total_ms\":"<<total
                 <<",\"long_prefill_h2d\":"<<long_task.expert_prefill<<"}\n"<<std::flush;
    }
    return 0;
}

// Exact token prefixes keep the cost of a 32-row follow-up independent
// of the tokenizer and chat template. Until the last turn only one token
// is sampled, so the whole next suffix comes from the source document.
int extend(int argc,char** argv) {
    const bool audit=argc>=11 && std::string_view(argv[argc-2])=="--logits";
    int end=argc-2*int(audit);
    const bool rt=end>=12 && std::string_view(argv[end-3])=="--flash-draft";
    const int rt_dir=end-2;
    end-=3*int(rt);
    const bool host_experts=end>=14 && std::string_view(argv[end-5])=="--host-experts";
    end-=5*int(host_experts);
    const int host_start=end+1;
    const bool interrupt=end>=11 && std::string_view(argv[end-2])=="--interrupt";
    const auto checkpoint=interrupt ? std::stoull(argv[end-1])*MiB : 0;
    end-=2*int(interrupt);
    const bool resize=std::string_view(argv[end-1])=="--resize";
    end-=int(resize);
    if (end<9 || end%2!=1)
        throw std::invalid_argument("flash_eval DIR --extend TEXT PREFIX WINDOW SPLIT GPU MiB [GPU MiB ...] "
                                    "[--resize] [--interrupt MiB] [--host-experts N RAM_MiB PIN_MiB CORES] "
                                    "[--flash-draft DIR CACHE_MiB] [--logits FILE]");
    Limits limits;
    limits.ram=3072*MiB;
    for (int i=7;i<end;i+=2) {
        limits.gpus.push_back(std::stoi(argv[i]));
        limits.caps.push_back(std::stoull(argv[i+1])*MiB);
    }
    const auto host=probe(limits.gpus);
    limits.cores=std::min(4u,host.cores);
    if (host_experts) {
        limits.ram=std::stoull(argv[host_start+1])*MiB;
        limits.pinned=std::stoull(argv[host_start+2])*MiB;
        limits.cores=std::min(unsigned(std::stoul(argv[host_start+3])),host.cores);
    }
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    const auto ids=qwen::Tokenizer(model.parts.front()).encode(read_text(argv[3]));
    const unsigned prefix=std::stoul(argv[4]);
    if (!prefix || ids.size()<std::size_t(prefix)+1312)
        throw std::invalid_argument("need a positive prefix followed by 1312 plain tokens");
    qwen::Request r;
    const unsigned window=std::stoul(argv[5]);
    r.split=std::stoul(argv[6]);
    r.context=window>=4096 || prefix+1344>16384 ? 262144 : 16384;
    r.sgemm=r.prefix_cache=true;
    if (rt) {
        r.context=std::max(65536u,(prefix+1344+4095)/4096*4096);
        r.codec_policy=CodecPolicy::phase;
        r.dispatch=qwen::Dispatch::graph;
        r.flash_draft=std::filesystem::u8path(argv[rt_dir]);
        r.mtp=2;
        r.adaptive_mtp=true;
    }
    if (host_experts) {
        r.codec_policy=CodecPolicy::phase;
        r.cpu_experts=std::stoul(argv[host_start]);
    }
    r.flash_checkpoint_bytes=rt && !interrupt ? std::stoull(argv[rt_dir+1])*MiB : checkpoint;
    flash::Runtime runtime(model,host,limits);
    std::uint64_t checkpoint_cap=0;
    qwen::Request other;
    unsigned guest_cached=0;
    std::ofstream output;
    if (audit) {
        output.exceptions(std::ios::failbit|std::ios::badbit);
        output.open(std::filesystem::u8path(argv[argc-1]),std::ios::binary);
    }
    for (unsigned n:{prefix,32u,256u,1024u}) {
        const auto previous=r.ids.size();
        auto cached=previous;
        if (interrupt && previous==prefix) {
            other=r;
            other.principal="guest";
            other.ids.assign(ids.end()-32,ids.end());
            const auto y=runtime.run(other);
            if (y.cached_tokens) throw std::runtime_error("cross-principal Flash cache hit");
            const auto size=flash::detail::checkpoint_bytes(r.context,prefix);
            if (size>checkpoint_cap) cached=0;
            if (size+flash::detail::checkpoint_bytes(r.context,32)<=checkpoint_cap) guest_cached=32;
            std::cout<<"{\"switch_ms\":"<<y.load_ms<<",\"checkpoint_cap\":"<<checkpoint_cap
                     <<",\"checkpoint_bytes\":"<<(cached ? size : 0)
                     <<",\"guest_first_ms\":"<<y.first_ms<<"}\n";
        }
        r.window=resize && cached ? std::min(window,n) : window;
        r.max_tokens=cached && n==1024 ? 32 : 1;
        r.ids.assign(ids.begin(),ids.begin()+previous+n);
        std::vector<float> logits;
        qwen::Callbacks cb;
        unsigned run_window=0;
        cb.on_plan=[&](const auto& p){
            run_window=p.window;
            checkpoint_cap=p.flash_checkpoint_bytes;
            if (rt && !p.flash_packed_experts) throw std::runtime_error("expected resident Flash RT experts");
        };
        if (audit) {
            logits.reserve(r.max_tokens*flash::detail::vocabulary);
            cb.on_sample=[&](auto scores,int){logits.insert(logits.end(),scores.begin(),scores.end());};
        }
        flash::Profile trace;
        const auto y=runtime.run(r,cb,rt ? nullptr : &trace);
        if (y.cached_tokens!=cached || y.prompt_tokens!=r.ids.size() || (rt ? run_window : trace.window)>r.window)
            throw std::runtime_error("unexpected Flash prefix reuse");
        if (audit) output.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
        const auto fresh=y.prompt_tokens-y.cached_tokens;
        std::cout<<"{\"cached\":"<<cached<<",\"new\":"<<fresh<<",\"window\":"<<(rt ? run_window : trace.window)
                 <<",\"prepare_ms\":"<<y.load_ms<<",\"pp\":"<<1000*fresh/y.prompt_ms<<",\"first_ms\":"<<y.first_ms
                 <<",\"request_first_ms\":"<<y.load_ms+y.first_ms
                 <<",\"pp_h2d\":"<<y.expert_prefill<<",\"decode_h2d\":"<<y.expert_bytes-y.expert_prefill
                 <<",\"host_rows\":"<<y.host_experts.rows<<",\"host_single\":"<<y.host_experts.single
                 <<",\"top\":"<<y.generated.front()<<",\"out\":"<<y.generated.size();
        if (y.generated.size()>1) std::cout<<",\"decode\":"<<1000*(y.generated.size()-1)/y.decode_ms;
        std::cout<<"}\n";
        if (!rt) print_profile(trace);
        std::cout.flush();
    }
    if (interrupt) {
        other.ids.push_back(1234);
        const auto y=runtime.run(other);
        if (y.cached_tokens!=guest_cached) throw std::runtime_error("unexpected Flash guest reuse");
        std::cout<<"{\"guest_cached\":"<<y.cached_tokens<<",\"guest_return_ms\":"<<y.load_ms+y.first_ms<<"}\n";
        // Displace the guest. Neither the resident nor the parked copy
        // should survive an explicit clear, even with identical text.
        auto probe=other;
        probe.principal="probe";
        probe.ids.resize(1);
        runtime.run(probe);
        runtime.clear_history();
        probe.ids.push_back(1234);
        other.ids.push_back(1234);
        if (runtime.run(probe).cached_tokens || runtime.run(other).cached_tokens)
            throw std::runtime_error("Flash prefix reused after clear");
    }
    return 0;
}

// A B A resets all sequence state without evicting expert weights. Only
// the first answer and its replay are expected to have the same token IDs.
int series(char** argv) {
    using Clock=std::chrono::steady_clock;
    Limits limits;
    limits.gpus={std::stoi(argv[3])};
    limits.caps={std::stoull(argv[4])*MiB};
    limits.ram=1024*MiB;
    const auto host=probe(limits.gpus);
    limits.cores=std::min(6u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    flash::Runtime runtime(model,host,limits);
    auto run=[&](const char* stage,const char* file,unsigned budget) {
        std::ifstream in(std::filesystem::u8path(file),std::ios::binary);
        if (!in) throw std::runtime_error("cannot read prompt");
        qwen::Request r;
        r.prompt.assign(std::istreambuf_iterator<char>(in),{});
        if (r.prompt.starts_with("\xef\xbb\xbf")) r.prompt.erase(0,3);
        r.max_tokens=budget;
        std::vector<Clock::time_point> samples;
        samples.reserve(budget);
        qwen::Callbacks cb;
        cb.on_sample=[&](auto,int){samples.push_back(Clock::now());};
        const auto y=runtime.run(r,cb);
        const auto steps=y.generated.size()-1;
        std::cout<<"{\"stage\":\""<<stage<<"\",\"input\":"<<y.prompt_tokens
                 <<",\"output\":"<<y.generated.size()<<",\"load_ms\":"<<y.load_ms
                 <<",\"ttft_ms\":"<<y.first_ms<<",\"prefill_tps\":"<<1e3*y.prompt_tokens/y.prompt_ms;
        if (steps) std::cout<<",\"decode_tps\":"<<1e3*steps/y.decode_ms;
        if (steps>=16) {
            auto rate=[&](size_t i){
                return 8/std::chrono::duration<double>(samples[i+8]-samples[i]).count();
            };
            std::cout<<",\"first8_tps\":"<<rate(0)<<",\"last8_tps\":"<<rate(steps-8);
        }
        std::cout<<",\"expert_prefill_bytes\":"<<y.expert_prefill
                 <<",\"expert_decode_bytes\":"<<y.expert_bytes-y.expert_prefill<<"}\n";
        return y.generated;
    };
    const auto a=run("first",argv[5],32);
    run("other",argv[6],6);
    if (a!=run("replay",argv[5],32)) throw std::runtime_error("replay changed token IDs");
    run("follow",argv[7],72);
    return 0;
}

// Compare a contiguous prefill with a resumed suffix. Stop after the first
// key in a group of four, so three more rows must complete the pending pool.
int resume(int argc,char** argv) {
    using namespace flash::detail;
    using Clock=std::chrono::steady_clock;
    const bool sgemm=std::string_view(argv[argc-1])=="--sgemm";
    const auto end=argc-int(sgemm);
    if (end<6 || end%2) throw std::invalid_argument("expected prompt and GPU / MiB pairs");

    Limits limits;
    for (int i=4;i<end;i+=2) {
        limits.gpus.push_back(std::stoi(argv[i]));
        limits.caps.push_back(std::stoull(argv[i+1])*MiB);
    }
    const auto host=probe(limits.gpus);
    limits.cores=std::min(5u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    std::ifstream in(std::filesystem::u8path(argv[3]),std::ios::binary);
    if (!in) throw std::runtime_error("cannot read prompt");
    const std::string text{std::istreambuf_iterator<char>(in),{}};
    const auto ids=qwen::Tokenizer(model.parts.front()).encode(text);
    if (ids.size()<4096 || ids.size()>max_context) throw std::invalid_argument("need 4096..262144 plain tokens");
    qwen::Request req;
    req.context=unsigned(ids.size());
    req.window=2048;
    req.sgemm=sgemm;
    const auto layout=plan(model,host,limits,req);
    if (layout.window<8) throw std::runtime_error("insufficient Flash resume window");
    Backbone run(model,limits.cores,layout);
    qwen::Completion stats;
    auto full=run.prefill(ids,layout.window,stats,{});
    run.reset();
    const auto prefix=(ids.size()-layout.window+3)/4*4+1;
    run.prefill(std::span(ids).first(prefix),layout.window,stats,{});
    const auto n=unsigned(ids.size()-prefix);
    const auto bytes=stats.expert_bytes;
    const auto start=Clock::now();
    auto next=run.forward(ids,n,true,stats,{});
    const auto seconds=std::chrono::duration<double>(Clock::now()-start).count();
    auto probabilities=[](auto& logits) {
        const auto top=std::max_element(logits.begin(),logits.end());
        const double high=*top;
        double sum=0;
        for (float v:logits) sum+=std::exp(v-high);
        for (auto& v:logits) v=float(std::exp(v-high)/sum);
        return top-logits.begin();
    };
    const auto first=probabilities(full), second=probabilities(next);
    double tv=0;
    for (unsigned i=0;i<vocabulary;++i) tv+=std::abs(double(full[i])-next[i])*.5;
    if (!std::isfinite(tv)) throw std::runtime_error("invalid resume distribution");
    std::cout<<"prefix="<<prefix<<" suffix="<<n<<" prefill_tps="<<n/seconds
             <<" expert_h2d="<<stats.expert_bytes-bytes<<" full_top="<<first
             <<" resume_top="<<second<<" tv="<<tv<<"\n";
    return 0;
}
} // namespace

#ifdef AE_CUDA
namespace {
int duet(int argc,char** argv) {
    const bool triple=std::string_view(argv[2])=="--verify-duet-three";
    const bool audit=triple || std::string_view(argv[2])=="--verify-duet";
    if (argc!=8 && argc!=11)
        throw std::invalid_argument("ae_flash_eval DIR --verify-duet|--verify-duet-three|--bench-duet GPU MiB GPU MiB RT_DIR [PROMPT_A PROMPT_B LIMIT]");
    Limits limits;
    limits.gpus={std::stoi(argv[3]),std::stoi(argv[5])};
    limits.caps={std::stoull(argv[4])*MiB,std::stoull(argv[6])*MiB};
    limits.ram=6144*MiB;
    limits.pinned=64*MiB;
    const auto host=probe(limits.gpus);
    limits.cores=std::min(4u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    const auto model=read_model({&path,1});
    std::array<qwen::Request,2> r;
    auto& a=r[0]; auto& b=r[1];
    a.context=65536;
    a.window=8192;
    a.prefix_cache=a.flash_turn_cache=a.sgemm=true;
    a.codec_policy=CodecPolicy::phase;
    a.dispatch=qwen::Dispatch::graph;
    a.flash_checkpoint_bytes=3840*MiB;
    a.flash_draft=std::filesystem::u8path(argv[7]);
    a.mtp=triple ? 2 : 1;
    a.max_tokens=argc==11 ? unsigned(std::stoul(argv[10])) : audit ? 40u : 160u;
    if (audit && a.max_tokens>256) throw std::invalid_argument("limit audit to 256 output rows");
    b=a;
    a.principal="left"; b.principal="right";
    a.prompt=argc==11 ? read_text(argv[8]) : "请写一篇六百字的短篇小说，开头是深夜一名邮差在天文台门口发现了一个奇怪的包裹。";
    b.prompt=argc==11 ? read_text(argv[9]) : "请用 Python 实现支持过期时间的 LRU 缓存，给出完整代码和五个单元测试。";
    if (audit && !triple) {
        a.sampling={.6f,.9f,20,42};
        b.sampling={.8f,.95f,0,905};
    }
    qwen::Plan plan{};
    qwen::Callbacks setup;
    setup.on_plan=[&](const auto& p){plan=p;};
    flash::Runtime run(model,host,limits,a,setup);
    std::array<qwen::Completion,2> serial;
    std::array<std::vector<float>,2> logits;
    std::array<qwen::Callbacks,2> cb;
    std::array<std::size_t,2> offset{};
    auto ms=[](auto start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
    auto start=Clock::now();
    for (unsigned i=0;i<2;++i) {
        qwen::Callbacks trace;
        trace.flash_duet_window=true;
        if (audit) {
            logits[i].reserve(std::size_t(r[i].max_tokens)*flash::detail::vocabulary);
            trace.on_sample=[&,i](auto scores,int){logits[i].insert(logits[i].end(),scores.begin(),scores.end());};
            cb[i].on_sample=[&,i](auto scores,int) {
                if (scores.size()!=flash::detail::vocabulary || offset[i]+scores.size()>logits[i].size() ||
                    std::memcmp(logits[i].data()+offset[i],scores.data(),scores.size_bytes()))
                    throw std::runtime_error("duet logit mismatch, lane "+std::to_string(i)+
                                             " token "+std::to_string(offset[i]/flash::detail::vocabulary));
                offset[i]+=scores.size();
            };
        }
        serial[i]=run.run(r[i],trace);
        run.clear_history();
    }
    const double baseline=ms(start);
    start=Clock::now();
    flash::DuetUsage use;
    const auto pair=run.run_duet(r,cb,&use);
    const double elapsed=ms(start);
    for (unsigned i=0;i<2;++i) {
        const auto& x=pair[i]; const auto& y=serial[i];
        const auto& t=x.flash_triple;
        const auto kept=x.verified_batches-x.repaired+t.first;
        if (x.generated!=y.generated || x.reason!=y.reason || x.cached_tokens ||
            (triple && !t.batches) || t.both>t.first || t.first>t.batches ||
            offset[i]!=logits[i].size() || x.proposed-t.batches+kept+1!=x.generated.size() ||
            (audit && x.expert_layers+flash::layers*kept!=y.expert_layers) ||
            (!audit && (x.accepted!=y.accepted || x.proposed!=y.proposed ||
                        x.repaired!=y.repaired || x.verified_batches!=y.verified_batches)))
            throw std::runtime_error("duet output or proposal mismatch");
    }
    const auto overlap=pair[0].pipelined_tokens+pair[1].pipelined_tokens;
    if (!overlap) throw std::runtime_error("no overlapping stages");
    if (audit) {
        if (!(pair[0].repaired+pair[1].repaired) || !(pair[0].accepted+pair[1].accepted))
            throw std::runtime_error("audit needs both draft acceptance and rejection");
        unsigned shown=0;
        cb={};
        cb[1].emit=[&](std::string_view){++shown;};
        cb[1].cancelled=[&]{return shown>=5;};
        const auto cancelled=run.run_duet(r,cb);
        if (cancelled[0].generated!=serial[0].generated || cancelled[1].reason!="cancelled" || shown!=5)
            throw std::runtime_error("duet cancellation affected peer");
    }
    std::cout<<"{\"audit\":"<<audit<<",\"split\":"<<plan.stages.front().end
             <<",\"three_row_batches\":["<<pair[0].flash_triple.batches<<","<<pair[1].flash_triple.batches<<"]"
             <<",\"preload_bytes\":"<<plan.flash_preload_bytes<<",\"planned_device_bytes\":"<<plan.device_bytes
             <<",\"peer_capacity\":"<<use.capacity<<",\"host_loan\":"<<use.host_reserve
             <<",\"state_bytes\":["<<use.state_bytes[0]<<","<<use.state_bytes[1]<<"]"
             <<",\"free_scratch\":["<<use.free_scratch[0]<<","<<use.free_scratch[1]<<"]"
             <<",\"prompt\":["<<pair[0].prompt_tokens<<","<<pair[1].prompt_tokens<<"]"
             <<",\"output\":["<<pair[0].generated.size()<<","<<pair[1].generated.size()<<"]"
             <<",\"accepted\":["<<pair[0].accepted<<","<<pair[1].accepted<<"]"
             <<",\"repaired\":["<<pair[0].repaired<<","<<pair[1].repaired<<"]"
             <<",\"overlapped_tokens\":"<<overlap<<",\"compared_logits\":"<<offset[0]+offset[1]
             <<",\"first_ms\":["<<pair[0].first_ms<<","<<pair[1].first_ms<<"]"
             <<",\"serial_ms\":"<<baseline<<",\"duet_ms\":"<<elapsed<<"}\n";
    return 0;
}
}
#endif

int main(int argc,char** argv) try {
#ifdef AE_CUDA
    if (argc>=3 && (std::string_view(argv[2])=="--verify-duet" || std::string_view(argv[2])=="--bench-duet" || std::string_view(argv[2])=="--verify-duet-three"))
        return duet(argc,argv);
#endif
    if (argc>=5 && argc%2==1 && (std::string_view(argv[2])=="--decode-pair" ||
        std::string_view(argv[2])=="--verify-pair" || std::string_view(argv[2])=="--verify-sampling" ||
        std::string_view(argv[2])=="--verify-fork" || std::string_view(argv[2])=="--verify-tail"))
        return decode_pair(argc,argv);
    if (argc==3 && std::string_view(argv[2])=="--template") return tool_history(argv[1]);
    if (argc>=6 && argc%2==0 && std::string_view(argv[2])=="--interleave") return interleave(argc,argv);
    if (argc>=3 && std::string_view(argv[2])=="--extend") return extend(argc,argv);
    if (argc>=3 && std::string_view(argv[2])=="--dialog") return dialog(argc,argv);
    if (argc>=3 && std::string_view(argv[2])=="--resume") return resume(argc,argv);
    if (argc==8 && std::string_view(argv[2])=="--series") return series(argv);
    using namespace ae;
    using namespace ae::flash::detail;
    const bool compare_cpu=argc==6 && std::string_view(argv[5])=="--cpu-reference";
    const bool limited=argc==7 && std::string_view(argv[5])=="--rows";
    if (argc<3 || (argc>5 && !compare_cpu && !limited))
        throw std::invalid_argument("flash_eval GGUF_DIR LOGITS [GPU [VRAM_MIB [--cpu-reference | --rows N]]]\n"
                                    "flash_eval GGUF_DIR --template | --decode-pair GPU VRAM_MIB [GPU VRAM_MIB ...] [--prompt FILE] [--flash-draft DIR]\n"
                                    "flash_eval GGUF_DIR --verify-pair GPU VRAM_MIB [GPU VRAM_MIB ...] [--prompt FILE] --flash-draft DIR\n"
                                    "flash_eval GGUF_DIR --verify-fork|--verify-tail GPU VRAM_MIB GPU VRAM_MIB --prompt FILE --flash-draft DIR\n"
                                    "flash_eval GGUF_DIR --verify-sampling GPU VRAM_MIB GPU VRAM_MIB [--prompt FILE] --flash-draft DIR\n"
                                    "flash_eval GGUF_DIR --interleave PROMPT GPU VRAM_MIB [GPU VRAM_MIB ...] [--layer N]\n"
                                    "flash_eval GGUF_DIR --series GPU VRAM_MIB A.txt B.txt C.txt\n"
                                    "flash_eval GGUF_DIR --resume PROMPT GPU VRAM_MIB [GPU VRAM_MIB ...] [--sgemm]");
    std::ifstream in(argv[2],std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    auto read=[&](auto* p,size_t n=1) { in.read(reinterpret_cast<char*>(p),sizeof(*p)*n); };
    char tag[8];
    unsigned count,vocab,chunks;
    read(tag,8); read(&count); read(&vocab); read(&chunks);
    if (std::string_view(tag,8)!="_logits_" || chunks!=1 || vocab!=vocabulary ||
        count<4 || count>max_context || count%2)
        throw std::invalid_argument("expect one Flash logit chunk of even size 4..262144");
    const unsigned goal=limited?std::stoul(argv[6]):count/2-1;
    if (!goal || goal>=count/2) throw std::invalid_argument("row count outside the scored suffix");
    std::vector<int> ids(count);
    read(ids.data(),count);
    if (std::ranges::any_of(ids,[&](int i){return unsigned(i)>=vocab;}))
        throw std::invalid_argument("unexpected token id");

    Limits limits;
    if (argc>3) {
        limits.gpus.push_back(std::stoi(argv[3]));
        limits.caps.push_back((argc>4 ? std::stoull(argv[4]) : 8192)*MiB);
    }
    const auto host=probe(limits.gpus);
    limits.cores=std::min(5u,host.cores);
    limit_cores(limits.cores,!limits.gpus.empty());
    const std::filesystem::path path(argv[1]);
    auto model=read_model({&path,1});
    qwen::Request req;
    req.context=count;
    req.window=std::min(full_context,count/2);
    auto layout=plan(model,host,limits,req);
    Backbone run(model,limits.cores,layout);
    // This optional second reference uses the same GGUF values as the GPU
    // and FP32 activations. A one-row window also tests chunk boundaries.
    std::unique_ptr<Backbone> oracle;
    if (compare_cpu) {
        Limits cpu;
        cpu.cores=limits.cores;
        cpu.ram=limits.ram-layout.workspace-layout.host_weights;
        auto single=req;
        single.window=1;
        oracle=std::make_unique<Backbone>(model,cpu.cores,plan(model,host,cpu,single));
    }
    qwen::Completion stats,cpu_stats;
    double cpu_tv=0,peak_cpu_tv=0;
    unsigned cpu_matched=0;
    std::vector<std::uint16_t> code(vocab);
    double total_tv=0, peak_tv=0, nll=0;
    unsigned matched=0, rows=0;
    for (unsigned pos=0;rows<goal;) {
        const unsigned n=pos<count/2 ? std::min(layout.window,count/2-pos) : 1;
        const auto y=run.forward(std::span(ids).first(pos+n),n,pos>=count/2,stats,{});
        std::vector<float> baseline;
        if (oracle) for (unsigned i=pos;i<pos+n;++i)
            baseline=oracle->forward(std::span(ids).first(i+1),1,i>=count/2,cpu_stats,{});
        pos+=n;
        if (y.empty()) continue;
        float scale,low;
        read(&scale); read(&low); read(code.data(),vocab);
        const auto top=std::max_element(y.begin(),y.end());
        const auto ref=std::max_element(code.begin(),code.end());
        if (code[top-y.begin()]==*ref) ++matched;
        double mass=0;
        for (float v:y) mass+=std::exp(double(v)-*top);
        nll+=std::log(mass)+*top-y[ids[pos]];
        if (oracle) {
            const auto best=std::max_element(baseline.begin(),baseline.end());
            cpu_matched+=(best-baseline.begin()==top-y.begin());
            double sum=0, distance=0;
            for (float v:baseline) sum+=std::exp(double(v)-*best);
            for (unsigned j=0;j<vocab;++j)
                distance+=std::abs(std::exp(double(baseline[j])-*best)/sum-
                                   std::exp(double(y[j])-*top)/mass);
            cpu_tv+=distance/2;
            peak_cpu_tv=std::max(peak_cpu_tv,distance/2);
        }
        double l1=0, drift=0;
        for (unsigned j=0;j<vocab;++j) if (code[j]) {
            const double d=std::exp(double(low)+double(scale)*code[j])-std::exp(double(y[j])-*top)/mass;
            l1+=std::abs(d);
            drift+=d;
        }
        const auto tv=(l1+std::abs(drift))/2;
        std::cout<<"pos "<<pos<<" ref "<<(ref-code.begin())<<" ae "<<(top-y.begin())<<" tv "<<tv<<'\n';
        total_tv+=tv;
        peak_tv=std::max(peak_tv,tv);
        ++rows;
    }
    std::cout<<"rows "<<rows<<" matched "<<matched<<" mean_tv "<<total_tv/rows
             <<" peak_tv "<<peak_tv<<" ppl "<<std::exp(nll/rows)
             <<" h2d "<<stats.expert_bytes<<'\n';
    if (oracle) std::cout<<"cpu_matched "<<cpu_matched<<" cpu_mean_tv "<<cpu_tv/rows
                         <<" cpu_peak_tv "<<peak_cpu_tv<<'\n';
    return std::isfinite(nll) && std::isfinite(total_tv) && std::isfinite(cpu_tv) ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
