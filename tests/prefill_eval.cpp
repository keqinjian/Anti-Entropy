// Compare identical token prefixes across separately installed SDKs. Keep
// the local reference private. It contains the full next-token logits.
#include <anti_entropy/engine.hpp>
#include "prefill_codec.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <future>
#include <iostream>
#include <cstring>
#include <iomanip>
#include <stdexcept>

using Scores=std::span<const float>;

static unsigned token_count(std::string_view text) {
    unsigned n=0;
    const auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),n);
    if (ec!=std::errc{} || end!=text.data()+text.size() || !n || n>262144)
        throw std::invalid_argument("expected a token count in 1..262144");
    return n;
}

static bool compare(int n,Scores ref,Scores scores,std::string_view gate,bool report=true,int observed=-1) {
    auto top=[](Scores v){return size_t(std::max_element(v.begin(),v.end())-v.begin());};
    const size_t a=top(ref), b=top(scores);
    double ref_margin=INFINITY,cur_margin=INFINITY;
    double p=0,q=0,delta=0,tv=0,error=0,norm=0;
    for (size_t i=0;i<scores.size();++i) {
        const double r=double(ref[a])-ref[i], s=double(scores[b])-scores[i];
        if (i!=a) ref_margin=std::min(ref_margin,r);
        if (i!=b) cur_margin=std::min(cur_margin,s);
        p+=std::exp(-r);
        q+=std::exp(-s);
        const double diff=double(ref[i])-scores[i];
        delta=std::max(delta,std::abs(diff));
        error+=diff*diff;
        norm+=double(ref[i])*ref[i];
    }
    const double offset=std::log(q)-std::log(p);
    double kl_pq=0,kl_qp=0;
    for (size_t i=0;i<scores.size();++i) {
        const double x=double(ref[i])-ref[a], y=double(scores[i])-scores[b];
        const double pi=std::exp(x)/p, qi=std::exp(y)/q;
        tv+=std::abs(pi-qi);
        if (!report || pi==qi) continue;
        // Center each KL term by pi-qi, which sums to zero. Use the larger
        // mass and expm1 to retain small differences without exponent overflow.
        const double d=(x-y)+offset;
        const double mass=d>=0 ? -pi*std::expm1(-d) : qi*std::expm1(d);
        kl_pq+=pi*d-mass;
        kl_qp+=mass-qi*d;
    }
    const double relative=std::sqrt(error/std::max(norm,1.e-60));
    if (!std::isfinite(relative+tv)) throw std::runtime_error("invalid probability distribution");
    const bool same=std::memcmp(ref.data(),scores.data(),scores.size_bytes())==0;
    const bool pass=tv/2<=1.e-4 && relative<=1.e-5;
    if (report) {
        std::cout<<std::setprecision(10)<<n<<','<<a<<','<<b<<','<<delta<<','<<tv/2<<','
                         <<relative<<','<<same<<','<<pass<<','<<ref_margin<<','<<cur_margin<<','
                         <<double(ref[a])-ref[b]<<','<<double(scores[b])-scores[a]<<','
                         <<kl_pq<<','<<kl_qp<<',';
        // Score the next real token from the supplied text, even when
        // both implementations pick a different most likely continuation.
        if (observed>=0)
            std::cout<<std::log(p)+double(ref[a])-ref[observed]<<','
                     <<std::log(q)+double(scores[b])-scores[observed];
        else std::cout<<',';
        std::cout<<'\n';
    }
    return gate=="bitwise"?same:gate=="strict"?pass:true;
}

// Leave another owner's prefix at page zero. Its three-window read doubles
// as a primary-only reference for the late reader of the long prompt.
static std::vector<float> prepare_fork(ae::Engine& engine,ae::Request& branch,std::span<const int> ids) {
    const auto tile=branch.window;
    branch.ids.assign(ids.begin(),ids.begin()+4*tile);
    bool stop=false;
    ae::Callbacks interrupt;
    interrupt.on_prefill=[&](size_t,size_t,size_t end) { stop=end>=tile; };
    interrupt.cancelled=[&] { return stop; };
    const auto aborted=engine.run(branch,interrupt);
    if (aborted.reason!="cancelled" || !aborted.generated.empty())
        throw std::runtime_error("cancelled helper produced a sample");

    branch.ids.resize(3*tile+1);
    auto other=branch;
    other.principal="primary-reference";
    std::vector<float> reference;
    ae::Callbacks capture;
    capture.on_sample=[&](Scores scores,int) { reference.assign(scores.begin(),scores.end()); };
    const auto out=engine.run(other,capture);
    if (reference.empty() || out.cached_tokens || out.prefill_relay.bytes || !out.kv_reserved_tokens)
        throw std::runtime_error("expected a cold primary-only reference with leased pages");
    return reference;
}

static void check_cancel(const char* weights,int gpu,unsigned vram_mib) {
    using namespace ae;
    auto model=read_model(std::array{std::filesystem::path(weights)});
    if (features(model).id!="qwen4-35b-a3b") throw std::invalid_argument("cancel requires Qwen4");
    Limits limits;
    limits.gpus={gpu};
    limits.caps={vram_mib*MiB};
    limits.ram=24576*MiB;
    limit_cores(limits.cores);
    auto host=probe(limits.gpus);
    Request req;
    req.prefix_cache=true;
    req.cpu_sampling=true; // Match the on_sample path on the retry.
    req.mtp=2;
    req.lookup=7;
    req.max_tokens=32;
    req.prompt="Copy the following numbers exactly, without commentary:\n"
               "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20";
    Engine engine(model,host,limits,req);
    bool stop=false;
    size_t sampled=0,written=0;
    Callbacks cb;
    cb.cancelled=[&] { return stop; };
    cb.on_prefill=[&](size_t total,size_t,size_t end) { stop=end==total; };
    cb.on_sample=[&](Scores,int) { ++sampled; };
    cb.emit=[&](auto) {
        if (stop) throw std::runtime_error("unexpected output after cancellation");
        // More sampled than written means we are inside a verified window.
        ++written;
        stop=written<sampled;
    };
    const auto early=engine.run(req,cb);
    if (early.reason!="cancelled" || sampled || !early.generated.empty())
        throw std::runtime_error("cancelled final prefill produced a sample");

    stop=false;
    cb.on_prefill={};
    const auto mid=engine.run(req,cb);
    if (mid.reason!="cancelled" || mid.cached_tokens || !mid.accepted || sampled<=written ||
        mid.generated.size()!=written)
        throw std::runtime_error("expected cancellation partway through a verified window");
    const auto retry=engine.run(req);
    if (retry.cached_tokens || retry.generated.size()<=written ||
        !std::equal(mid.generated.begin(),mid.generated.end(),retry.generated.begin()))
        throw std::runtime_error("cancelled prefix leaked or retry diverged");
    std::cerr<<"cancelled at final prefill and after "<<written<<" writes, cold retry matched\n";
}

int main(int argc,char** argv) try {
    using namespace ae;
    if (argc>1 && std::string_view(argv[1])=="cancel") {
        if (argc!=5) throw std::invalid_argument("ae_prefill_eval cancel DIR GPU VRAM_MIB");
        check_cancel(argv[2],std::stoi(argv[3]),token_count(argv[4]));
        return 0;
    }
    if (argc>1 && std::string_view(argv[1])=="codec") {
        if (argc<4) throw std::invalid_argument("ae_prefill_eval codec DIR PROMPT [--gpu N] "
            "[--vram-mib 24576] [--ram-mib 16384] [--fixed-layers 8] [--window 1024] "
            "[--context 16384] [--input 8192] [--max-tokens 24] [--rounds 2] [--reverse] [--plan-only]");
        return qwen::detail::CodecTrial({argv+4,size_t(argc-4)}).run(argv[2],argv[3]);
    }
    if (argc<6 || (std::string_view(argv[4])!="save" && std::string_view(argv[4])!="compare"))
        throw std::invalid_argument("ae_prefill_eval DIR PROMPT WINDOW save|compare REFERENCE "
                                    "[--sgemm] [--projection-cache] [--context N] [--prefix N ...] "
                                    "[--tails|--resume [--parallel N]] [--gate bitwise|strict] [--cpu-experts N] [--cores N] "
                                    "[--flash-draft DIR --flash-checkpoint-mib N] "
                                    "[--vram-mib N --next-vram-mib N ... --ram-mib N --pinned-mib N] [--prefill-helper [--helper-vram-mib N ...] [--prefill-cut N ...]] [--gpu N ...] [--split N] [--matmul MODE] [--boost-prefix N] [--boost-attention fast] [--codec-policy POLICY] [--graph]");
    bool sgemm=false,retain=false,tails=false,helper=false,resume=false,passed=true;
    unsigned parallel=1,context=0,cpu_experts=0,cores=4;
    bool graph=false,boost=false;
    std::vector<unsigned> positions;
    uint64_t cap=0,ram=24576*MiB,pinned=0;
    std::filesystem::path flash_draft;
    uint64_t checkpoint=0;
    unsigned split=0;
    std::vector<uint64_t> extra_caps;
    std::vector<unsigned> cuts;
    std::string_view gate;
    bool fast_attention=false;
    int boost_prefix=qwen::default_boost_prefix;
    MatmulMode mode=MatmulMode::strict;
    CodecPolicy policy=CodecPolicy::baseline;
    codec::TransferMode transfer=codec::TransferMode::serial;
    Limits limits;
    for (int i=6;i<argc;++i) {
        const std::string_view opt=argv[i];
        if (opt=="--sgemm") sgemm=true;
        else if (opt=="--projection-cache") retain=true;
        else if (opt=="--graph") graph=true;
        else if (opt=="--resume") resume=true;
        else if (opt=="--flash-draft" && i+1<argc) flash_draft=std::filesystem::u8path(argv[++i]);
        else if (opt=="--flash-checkpoint-mib" && i+1<argc) checkpoint=token_count(argv[++i])*MiB;
        else if (opt=="--context" && i+1<argc) context=token_count(argv[++i]);
        else if (opt=="--prefix" && i+1<argc) {
            const unsigned n=token_count(argv[++i]);
            if (n==262144 || (!positions.empty() && n<=positions.back()))
                throw std::invalid_argument("--prefix values must increase strictly and leave one output token");
            positions.push_back(n);
        }
        else if (opt=="--parallel" && i+1<argc) parallel=std::stoul(argv[++i]);
        else if (opt=="--cpu-experts" && i+1<argc) cpu_experts=std::stoul(argv[++i]);
        else if (opt=="--cores" && i+1<argc) cores=token_count(argv[++i]);
        else if (opt=="--vram-mib" && i+1<argc) cap=token_count(argv[++i])*MiB;
        else if (opt=="--ram-mib" && i+1<argc) ram=token_count(argv[++i])*MiB;
        else if (opt=="--pinned-mib" && i+1<argc) pinned=token_count(argv[++i])*MiB;
        else if (opt=="--prefill-cut" && i+1<argc) cuts.push_back(token_count(argv[++i]));
        else if (opt=="--split" && i+1<argc) split=std::stoul(argv[++i]);
        else if ((opt=="--next-vram-mib" || opt=="--helper-vram-mib") && i+1<argc) extra_caps.push_back(std::stoull(argv[++i])*MiB);
        else if (opt=="--gate" && i+1<argc) {
            gate=argv[++i];
            if (gate!="strict" && gate!="bitwise") throw std::invalid_argument("gate must be strict or bitwise");
        }
        else if (opt=="--prefill-helper") helper=true;
        else if (opt=="--tails") tails=true;
        else if (opt=="--codec-policy" && i+1<argc) policy=parse_codec_policy(argv[++i]);
        else if (opt=="--handoff" && i+1<argc) transfer=codec::parse_transfer(argv[++i]);
        else if (opt=="--boost-attention" && i+1<argc) {
            if (std::string_view(argv[++i])!="fast") throw std::invalid_argument("expected --boost-attention fast");
            fast_attention=true;
        }
        else if (opt=="--boost-prefix" && i+1<argc) {
            const std::string_view value=argv[++i];
            boost_prefix=value=="0" ? 0 : token_count(value);
        }
        else if (opt=="--matmul" && i+1<argc) {
            const std::string_view name=argv[++i];
            boost=name=="boost";
            if (!boost) mode=parse_matmul(name);
        }
        else if (opt=="--gpu" && i+1<argc) {
            int id=std::stoi(argv[++i]);
            if (id<0 || std::find(limits.gpus.begin(),limits.gpus.end(),id)!=limits.gpus.end())
                throw std::invalid_argument("invalid or duplicate GPU");
            limits.gpus.push_back(id);
        } else throw std::invalid_argument("unexpected prefill option");
    }
    const bool save=std::string_view(argv[4])=="save";
    std::ifstream file(argv[2],std::ios::binary);
    if (!file) throw std::runtime_error("prompt file not found");
    std::string prompt{std::istreambuf_iterator<char>(file),{}};
    auto model=read_model(std::array{std::filesystem::path(argv[1])});
    const bool next=flash::matches(model);
    const bool custom=!positions.empty();
    if ((custom || context) && !next && features(model).id!="qwen4-35b-a3b")
        throw std::invalid_argument("--prefix and --context require Qwen4 or Flash");
    if (custom && (tails || parallel!=1))
        throw std::invalid_argument("--prefix requires a single lane without --tails");
    if ((resume && tails) || (save && !gate.empty()))
        throw std::invalid_argument("use --resume without --tails, and --gate only for compare");
    if (next && resume && !custom)
        throw std::invalid_argument("Flash --resume requires explicit --prefix positions");
    if ((!flash_draft.empty() || checkpoint) && (!next || !resume || flash_draft.empty() || !checkpoint))
        throw std::invalid_argument("use --flash-draft and --flash-checkpoint-mib together with Flash --resume");
    if (!custom) {
        if (resume) positions={4097,4098,4161,4487,5565,8192};
        else if (next) positions={32,128,257,512,1024,1025};
        else if (tails) positions={167,649,1024,1025,1031,1055,1056,1157,2048,2079,4095,4096,4097,8191,8192};
        else positions={1024,1025,2048,3073,4095,4096,4097,8191,8192};
    }
    // Round up only the automatic capacity, including the one sampled token.
    if (!context) context=std::max(next ? 2048u : 16384u,(positions.back()/64+1)*64);
    qwen::check_context(positions.back(),1,context);
    qwen::Tokenizer tokenizer(model.parts.front());
    auto tokens=next ? tokenizer.encode(prompt) : tokenizer.chat(prompt,false);
    if (next && resume && tokens.size()<=positions.back())
        throw std::invalid_argument("Flash teacher forcing requires a real token after the final prefix");
    if (tokens.size()<std::size_t(positions.back())) throw std::invalid_argument("insufficient tokens for last prefix");
    limits.cores=cores;
    if (limits.gpus.empty()) limits.gpus.push_back(0);
    limits.caps.assign(limits.gpus.size(),next ? 40960*MiB : UINT64_MAX);
    if (cap) limits.caps.front()=cap;
    if (!extra_caps.empty()) {
        if (limits.gpus.size()!=extra_caps.size()+1 || std::ranges::find(extra_caps,0)!=extra_caps.end())
            throw std::invalid_argument("supply one nonzero --next-vram-mib per additional GPU, in order");
        std::copy(extra_caps.begin(),extra_caps.end(),limits.caps.begin()+1);
    }
    if (limits.gpus.size()>1) limits.pinned=512*MiB;
    if (pinned) limits.pinned=pinned;
    limits.ram=ram;
    limit_cores(limits.cores);
    auto host=probe(limits.gpus);
    Request req;
    req.context=context;
    req.split=split;
    req.sgemm=!next || sgemm;
    req.matmul=mode;
    req.boost_prefix=boost_prefix;
    req.fast_attention=fast_attention;
    req.codec_policy=policy;
    req.cpu_experts=cpu_experts;
    req.handoff=transfer;
    if (graph) req.dispatch=qwen::Dispatch::graph;
    req.prefill_helper=helper;
    req.prefill_cuts=std::move(cuts);
    req.prefix_cache=resume;
    if (!flash_draft.empty()) {
        req.flash_draft=flash_draft;
        req.flash_checkpoint_bytes=checkpoint;
        req.mtp=2;
        req.adaptive_mtp=true;
    }
    req.window=std::stoul(argv[3]);
    req.max_tokens=1;
    if (!parallel || parallel>8 || (parallel>1 && (!resume || req.window<128 || req.window>1024)))
        throw std::invalid_argument("multiple lanes need --resume, --parallel 2..8 and a 128..1024 window");
    if (parallel>1) {
        req.parallel=parallel;
        req.kv_pool_tokens=req.context;
        req.batch_decode=req.batch_verify=req.adaptive_mtp=true;
        req.mtp=2;
        req.lookup=7;
    }
    if (retain) req.projection_cache=UINT64_MAX;
    if (boost) {
        const auto recipe=boost_matmul(model,host,limits,req);
        if (!recipe) throw std::invalid_argument("Boost is unavailable on this model and device plan");
        req.matmul=*recipe;
        req.sgemm=true;
    }
    Callbacks audit;
    unsigned idle_minimum=0;
    audit.on_plan=[&](const auto& plan) {
        if (checkpoint && !plan.flash_packed_experts)
            throw std::runtime_error("expected resident packed Flash experts");
        idle_minimum=plan.helper_minimum(false);
        if (policy==CodecPolicy::adaptive && !plan.adaptive_layers)
            throw std::runtime_error("reversible panels inactive: "+plan.codec_decision);
        if (mapped_policy(policy) && !plan.mapped_weights)
            throw std::runtime_error("expert mapping inactive: "+plan.codec_decision);
        if (cpu_experts && !plan.cpu_gate_slots)
            throw std::runtime_error("CPU gate support inactive: "+plan.codec_decision);
        if (plan.prefill_helper)
            std::cerr<<"GPU "<<plan.prefill_helper->device<<" prefill layers [0,"<<plan.prefill_helper->end
                     <<"), "<<plan.prefill_helper->bytes<<" bytes\n";
        for (const auto& stage:plan.stages)
            std::cerr<<"GPU "<<stage.device<<" layers ["<<stage.begin<<","<<stage.end<<")\n";
    };
    Engine engine(model,host,limits,req,audit);
    auto branch=req;
    std::vector<float> reference;
    if (helper && parallel>1) reference=prepare_fork(engine,branch,tokens);
    std::fstream data(argv[5],std::ios::binary|(save?std::ios::out:std::ios::in));
    data.exceptions(std::ios::failbit|std::ios::badbit);
    if (!save) std::cout << "tokens,reference_top1,current_top1,max_abs_logit,total_variation,logit_rel_l2,bitwise,strict,"
                            "reference_margin_nats,current_margin_nats,reference_cross_gap_nats,current_cross_gap_nats,"
                            "kl_reference_to_current_nats,kl_current_to_reference_nats,"
                            "reference_nll,current_nll\n";
    unsigned previous=0;
    uint64_t key=0;
    req.ids.reserve(positions.back());
    for (unsigned n:positions) {
        while (req.ids.size()<n) {
            const int id=tokens[req.ids.size()];
            req.ids.push_back(id);
            key=key*1000003+id;
        }
        Callbacks cb;
        std::future<Completion> reader;
        if (!previous && !reference.empty()) cb.on_prefill=[&](size_t,size_t,size_t end) {
            if (end!=req.window) return;
            // Start after window one. The helper must return its first
            // three windows before it overwrites the recurrence for four.
            reader=std::async(std::launch::async,[&] {
                Callbacks check;
                check.on_sample=[&](Scores scores,int) {
                    if (scores.size()!=reference.size() ||
                        !compare(int(branch.ids.size()),reference,scores,gate=="bitwise"?"bitwise":"strict",false))
                        throw std::runtime_error("fork differs from primary-only reference");
                };
                return engine.run(branch,check);
            });
        };
        // Engine first_ms includes the synchronous audit callback. Exclude
        // reference I/O and the full-vocabulary comparison from sample time.
        double audit_ms=0;
        cb.on_sample=[&](Scores scores,int) {
            const auto start=std::chrono::steady_clock::now();
            if (scores.empty() || !std::ranges::all_of(scores,[](float x){ return std::isfinite(x); }))
                throw std::runtime_error("missing or non-finite scores");
            if (next && resume && scores.size()!=size_t(tokenizer.size()))
                throw std::runtime_error("expected complete Flash vocabulary");
            // Include the target itself in the Flash audit fingerprint. The
            // final next token is not part of any later prefix in the file.
            const auto fingerprint=next && resume ? key*1000003+tokens[n] : key;
            const std::array<uint64_t,3> header{uint64_t(n),fingerprint,scores.size()};
            if (save) {
                data.write(reinterpret_cast<const char*>(header.data()),sizeof(header));
                data.write(reinterpret_cast<const char*>(scores.data()),scores.size_bytes());
            } else {
                auto check=header;
                data.read(reinterpret_cast<char*>(check.data()),sizeof(check));
                if (check!=header) throw std::invalid_argument("different prefix or vocabulary");
                std::vector<float> ref(scores.size());
                data.read(reinterpret_cast<char*>(ref.data()),scores.size_bytes());
                if (!compare(int(n),ref,scores,gate,true,n<tokens.size()?tokens[n]:-1)) passed=false;
            }
            audit_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        };
        const auto out=engine.run(req,cb);
        if (out.generated.size()!=1) throw std::runtime_error("expected one sample");
        const double first_ms=out.first_ms-audit_ms;
        const auto fresh=out.prompt_tokens-out.cached_tokens;
        std::cerr<<std::setprecision(10)<<"{\"prefix\":"<<n<<",\"cached_tokens\":"<<out.cached_tokens;
        if (next && resume) {
            std::cerr<<",\"matmul\":\""<<matmul_name(req.matmul)<<"\",\"prefill_window\":"
                     <<out.prefill_relay.window<<",\"chunks\":[";
            bool comma=false;
            for (auto [rows,count]:out.prefill_chunks) {
                std::cerr<<(comma ? ",[" : "[")<<rows<<','<<count<<']';
                comma=true;
            }
            std::cerr<<']';
        }
        std::cerr<<",\"new_tokens\":"<<fresh<<",\"prompt_ms\":"<<out.prompt_ms
                 <<",\"cpu_picks\":"<<out.cpu_picks<<",\"expert_prefill_bytes\":"<<out.expert_prefill
                 <<",\"qsa_interval_rows\":"<<out.qsa_interval_rows
                 <<",\"prefill_dense_rows\":{\"fp32\":"<<out.prefill_dense.fp32<<",\"f16\":"<<out.prefill_dense.f16
                 <<",\"f16x2\":"<<out.prefill_dense.f16x2<<",\"q8_digits\":"<<out.prefill_dense.q8_digits
                 <<",\"q8_block32\":"<<out.prefill_dense.q8_block32<<'}'
                 <<",\"prefill_expert_rows\":{\"fp32\":"<<out.prefill_experts.fp32<<",\"f16\":"<<out.prefill_experts.f16
                 <<",\"i8\":"<<out.prefill_experts.i8<<",\"i8x2\":"<<out.prefill_experts.i8x2
                 <<",\"i8x3\":"<<out.prefill_experts.i8x3
                 <<",\"i8x4\":"<<out.prefill_experts.i8x4<<'}'
                 <<",\"prefill_tps\":"<<1000.*fresh/out.prompt_ms<<",\"first_ms\":"<<first_ms
                 <<",\"sample_ms\":"<<first_ms-out.prompt_ms<<",\"sample\":"<<out.generated.front()
                 <<",\"audit_ms\":"<<audit_ms<<",\"handoff_bytes\":"<<out.prefill_relay.bytes
                 <<",\"handoff_wire_bytes\":"<<out.prefill_relay.wire
                 <<",\"handoff_ms\":"<<out.prefill_relay.copy_ms<<"}\n";
        if (!previous && !reference.empty()) {
            if (!reader.valid()) throw std::runtime_error("missing first-window progress");
            const auto fork=reader.get();
            if (fork.generated.size()!=1 || fork.shared_prefix_tokens!=3*req.window ||
                fork.cached_tokens!=fork.shared_prefix_tokens || fork.prefill_relay.bytes)
                throw std::runtime_error("late reader did not inherit exactly three full windows");
            std::cerr<<"cancelled and resumed, forked "<<fork.shared_prefix_tokens
                     <<" tokens, handed off "<<out.prefill_relay.bytes<<" bytes\n";
        }
        if (resume) {
            if (out.cached_tokens!=previous) throw std::runtime_error("resume missed the requested prefix");
            const bool handoff=helper && !previous && (!custom || n>=idle_minimum);
            if (!next && bool(out.prefill_relay.bytes)!=handoff)
                throw std::runtime_error("unexpected prefill handoff, check the cold prefix and window");
            previous=n;
        }
    }
    if (!passed) return 2;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
