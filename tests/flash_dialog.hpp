#pragma once

// Retain actual assistant text between requests. User-visible TTFT includes
// tokenization and previous-message formatting. The optional audit replays
// the same final conversation as another principal without any KV reuse.
namespace {
using Clock=std::chrono::steady_clock;

std::string read_text(const char* path) {
    std::ifstream f(std::filesystem::u8path(path),std::ios::binary);
    if (!f) throw std::runtime_error("cannot read Flash dialog prompt");
    std::string s{std::istreambuf_iterator<char>(f),{}};
    if (s.starts_with("\xef\xbb\xbf")) s.erase(0,3);
    return s;
}

double variation(std::span<const float> a,std::span<const float> b) {
    auto norm=[](auto x) {
        const double top=*std::max_element(x.begin(),x.end());
        double mass=0;
        for (float u:x) mass+=std::exp(u-top);
        return top+std::log(mass);
    };
    const auto p=norm(a),q=norm(b);
    double tv=0;
    for (size_t j=0;j<a.size();++j) tv+=std::abs(std::exp(a[j]-p)-std::exp(b[j]-q));
    return tv/2;
}

void print_profile(const ae::flash::Profile& profile) {
    for (const auto& s:profile.stages) {
        std::cout<<"{\"device\":"<<s.layout.device<<",\"begin\":"<<s.layout.begin<<",\"end\":"<<s.layout.end
                 <<",\"slots\":"<<s.layout.slots<<",\"loan\":"<<s.layout.kv_loan_slots
                 <<",\"decode_loan\":"<<s.layout.decode_extra_slots;
        auto phase=[](const char* name,const auto& t) {
            std::cout<<",\""<<name<<"\":{\"rows\":"<<t.rows<<",\"us\":"<<t.us<<",\"h2d\":"<<t.expert_bytes<<"}";
        };
        phase("first",s.first);
        phase("repeat",s.repeat);
        phase("decode",s.decode);
        std::cout<<"}\n";
    }
}

int dialog(int argc,char** argv) {
    using namespace ae;
    const bool audit=std::string_view(argv[argc-1])=="--audit";
    int end=argc-int(audit);
    const bool direct=std::string_view(argv[end-1])=="--direct";
    end-=int(direct);
    const bool train=end>=11 && std::string_view(argv[end-2])=="--train";
    end-=2*int(train);
    if (end<9 || end%2!=1)
        throw std::invalid_argument("flash_eval DIR --dialog PROMPT FOLLOW WINDOW SPLIT GPU MiB [GPU MiB ...] [--train FILE] [--direct] [--audit]");
    Limits limits;
    limits.ram=3072*MiB;
    for (int i=7;i<end;i+=2) {
        limits.gpus.push_back(std::stoi(argv[i]));
        limits.caps.push_back(std::stoull(argv[i+1])*MiB);
    }
    const auto host=probe(limits.gpus);
    limits.cores=std::min(5u,host.cores);
    limit_cores(limits.cores);
    const std::filesystem::path path(argv[1]);
    auto model=read_model({&path,1});
    qwen::Request r;
    r.messages.push_back({"user",read_text(argv[3])});
    r.window=unsigned(std::stoul(argv[5]));
    r.split=unsigned(std::stoul(argv[6]));
    r.context=r.window>=4096 ? 262144 : 16384;
    r.prefix_cache=r.preserve_thinking=true;
    r.sgemm=!direct;
    r.max_tokens=1024;
    auto ms=[](Clock::time_point t) {return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
    flash::Profile prior;
    if (train) {
        const auto t0=Clock::now();
        auto cold=r;
        cold.messages.front().content=read_text(argv[end+1]);
        const auto y=flash::Runtime(model,host,limits,cold,{}).run(cold,{},&prior);
        std::cout<<"{\"train_ms\":"<<ms(t0)<<",\"prompt\":"<<y.prompt_tokens
                 <<",\"output\":"<<y.generated.size()<<",\"finish\":"<<quote(y.reason)<<"}\n";
        print_profile(prior);
        std::cout.flush();
    }
    const auto start=Clock::now();
    flash::Runtime runtime(model,host,limits,r,{},train?&prior:nullptr);
    std::cout<<"{\"load_ms\":"<<ms(start)<<",\"model_bytes\":"<<model.bytes
             <<",\"context\":"<<r.context<<",\"window\":"<<r.window
             <<",\"sgemm\":"<<(r.sgemm?"true":"false")<<",\"cores\":"<<limits.cores
             <<",\"ram\":"<<limits.ram<<",\"pinned\":"<<limits.pinned<<"}\n";
    std::string answer;
    std::vector<float> logits;
    auto ask=[&](const char* turn,const std::string& question) {
        if (!question.empty()) {
            r.messages.push_back({"assistant",answer});
            r.messages.push_back({"user",question});
        }
        answer.clear();
        logits.clear();
        double visible=0;
        qwen::Callbacks cb;
        flash::Profile trace;
        std::vector<double> gaps;
        gaps.reserve(r.max_tokens);
        const auto t0=Clock::now();
        double last=0;
        cb.emit=[&](std::string_view piece) {
            if (!visible && piece.find_first_not_of(" \r\n\t")!=piece.npos) visible=ms(t0);
            answer+=piece;
        };
        cb.on_sample=[&](auto scores,int) {
            const auto now=ms(t0);
            if (last) gaps.push_back(now-last);
            last=now;
            if (audit && logits.empty()) logits.assign(scores.begin(),scores.end());
        };
        auto y=runtime.run(r,cb,&trace);
        const auto elapsed=ms(t0);
        std::uint64_t upload=0;
        for (const auto& stage:trace.stages)
            upload+=stage.first.expert_bytes+stage.repeat.expert_bytes+stage.decode.expert_bytes;
        if (upload!=y.expert_bytes)
            throw std::runtime_error("stage accounting disagrees with request totals");
        std::cout<<"{\"turn\":"<<quote(turn)<<",\"prompt\":"<<y.prompt_tokens<<",\"cached\":"<<y.cached_tokens
                 <<",\"output\":"<<y.generated.size()<<",\"finish\":"<<quote(y.reason)
                 <<",\"visible_ms\":"<<visible<<",\"total_ms\":"<<elapsed
                 <<",\"pp\":"<<1000.0*(y.prompt_tokens-y.cached_tokens)/y.prompt_ms;
        if (!gaps.empty()) {
            std::sort(gaps.begin(),gaps.end());
            std::cout<<",\"decode\":"<<1000.0*gaps.size()/y.decode_ms
                     <<",\"gap95_ms\":"<<gaps[(gaps.size()*95-1)/100]
                     <<",\"max_gap_ms\":"<<gaps.back();
        }
        std::cout<<",\"device_routes\":"<<y.expert_device_layers;
        std::cout<<",\"pp_h2d\":"<<y.expert_prefill<<",\"decode_h2d\":"<<y.expert_bytes-y.expert_prefill
                 <<",\"answer\":"<<quote(answer)<<"}\n";
        print_profile(trace);
        std::cout.flush();
        return y;
    };
    auto first=ask("read",{});
    const auto a=answer.find("683421"),b=answer.find("953036"),c=answer.find("471922");
    const bool retrieved=a<b && b<c && c!=std::string::npos;
    auto follow=ask("short","第一份材料中原型二的工单号码是多少？只返回六位数字。");
    const bool correct=answer=="953036";
    auto added=ask("append",read_text(argv[4]));
    if (first.cached_tokens || !follow.cached_tokens || !added.cached_tokens)
        throw std::runtime_error("expected two exact dialog extensions");
    std::cout<<"{\"ordered_ids\":"<<(retrieved?"true":"false")
             <<",\"follow_id\":"<<(correct?"true":"false")<<"}\n";
    if (audit) {
        const auto ref=logits;
        r.principal="second";
        auto replay=ask("other",{});
        if (replay.cached_tokens || added.prompt_tokens!=replay.prompt_tokens)
            throw std::runtime_error("unexpected dialog identity");
        std::cout<<"{\"first_tv\":"<<variation(ref,logits)<<",\"same_tokens\":"
                 <<(added.generated==replay.generated?"true":"false")<<"}\n";
    }
    return 0;
}
} // namespace
