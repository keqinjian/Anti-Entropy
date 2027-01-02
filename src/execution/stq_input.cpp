#include "execution/stq_input.hpp"
#include "execution/stq_weights.hpp"
#include "backends/qwen_ops.cuh"
#include "codec/batch.cuh"
#include "core/read_view.hpp"
#include "model/stq.hpp"
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>

namespace ae::stq {
namespace {
using Json=nlohmann::json;
constexpr int vocab=248320, width=2048, stride=4*width;
constexpr size_t token_row=(width/32)*34, ple_row=(128/32)*18;
constexpr size_t token_bytes=size_t(vocab)*token_row;
constexpr size_t ring_bytes=9*stride*sizeof(float);

bool use_host_tables() {
    if (const char* mode=std::getenv("AE_STQ_HOST_INPUT"))
        return std::string_view(mode)=="1";
    size_t free,total;
    cuda::check(cudaMemGetInfo(&free,&total));
    return total<=(32ull<<30);
}

size_t packet_bytes(size_t rows,bool host) {
    return (1+17*rows)*sizeof(int)+(host ? rows*(token_row+16*ple_row) : 0);
}

qwen::PleIndex read_index(const Container& file) {
    const auto meta=Json::parse(file.read("meta"));
    const auto& tables=meta.at("tensors");
    const auto& token=tables.at("token_embd.weight");
    const auto& ple=tables.at("per_layer_token_embd.weight");
    const int rows=ple.at("shape").at(1).get<int>();
    const auto bytes=static_cast<size_t>(rows)*ple_row;
    if (token.at("type")!="Q8_0" || token.at("offset")!=0 || token.at("bytes")!=token_bytes ||
        token.at("shape")!=std::array{width,vocab} || ple.at("type")!="IQ4_NL" ||
        ple.at("offset")!=token_bytes || ple.at("bytes")!=bytes || rows<=0 ||
        ple.at("shape")!=std::array{128,rows} || token_bytes+bytes!=file.at("gguf").bytes)
        throw std::runtime_error("expected Qwen4 Q8_0 token and IQ4_NL PLE tables");
    const auto& kv=meta.at("gguf_kv");
    return {kv.at("qwen4exp.ple.eos_token_id").get<int>(),
            kv.at("qwen4exp.ple.layer_multipliers").get<std::array<uint64_t,3>>(),
            kv.at("qwen4exp.ple.head_offsets").get<std::array<int,16>>(),
            kv.at("qwen4exp.ple.head_vocab_sizes").get<std::array<int,16>>(),rows};
}
}

qwen::Tokenizer tokenizer(const Container& file) {
    const auto info=Json::parse(file.read("tokenizer/tokenizer.json"));
    const auto dict=Json::parse(file.read("tokenizer/vocab.json"));
    const auto kinds=Json::parse(file.read("tokenizer/token_type.json"));
    if (info.at("vocab_size")!=vocab || dict.size()!=vocab || kinds.size()!=vocab)
        throw std::runtime_error("unexpected STQ vocabulary size");
    std::vector<std::string> pieces(vocab), types(vocab), pairs;
    for (const auto& [piece,id]:dict.items()) pieces.at(id.get<size_t>())=piece;
    for (int i=0;i<vocab;++i) types[i]=std::to_string(kinds.at(i).get<int>());
    std::istringstream merges(file.read("tokenizer/merges.txt"));
    pairs.reserve(info.at("n_merges").get<size_t>());
    for (std::string pair;std::getline(merges,pair);) pairs.push_back(std::move(pair));
    if (pairs.size()!=info.at("n_merges")) throw std::runtime_error("incomplete STQ merge list");
    return {info.at("pre").get<std::string>(),std::move(pieces),std::move(types),std::move(pairs)};
}

Input::Input(const Container& file,const Weights& weights,int n)
    : weights_(weights),index_(read_index(file)),capacity_(n),
      host_(use_host_tables() ? std::make_unique_for_overwrite<std::byte[]>(file.at("gguf").bytes) : nullptr),
      packet_(packet_bytes(n,bool(host_))),tables_(host_ ? 0 : file.at("gguf").bytes),
      picks_(packet_bytes(n,bool(host_))),
      features_(sizeof(float)*width*n),keys_(sizeof(float)*stride*n),
      values_(sizeof(float)*width*n),factors_(sizeof(float)*8*n),
      ring_(ring_bytes),backup_(ring_bytes),undo_(n>=2 ? std::min(n,trial_rows)*stride*sizeof(float) : 0) {
    const auto data=file.at("gguf");
    BinaryFile source(file.path());
    constexpr size_t chunk=256u<<20;
    if (host_) {
        for (size_t i=0;i<data.bytes;i+=chunk)
            source.read(data.offset+i,host_.get()+i,std::min(chunk,data.bytes-i));
        return;
    }
    const ReadView::Source map(source);
    for (size_t i=0;i<data.bytes;i+=chunk) {
        const auto bytes=std::min(chunk,data.bytes-i);
        const ReadView view(map,data.offset+i,bytes);
        cuda::check(cudaMemcpy(tables_.data()+i,view.data(),bytes,cudaMemcpyHostToDevice));
    }
}

void Input::embed(std::span<const int> ids,int pos,float* residual,cudaStream_t s) {
    if (ids.empty() || ids.size()>size_t(capacity_)) throw std::invalid_argument("invalid STQ input batch");
    const int n=int(ids.size());
    // Prefix the gather indices with the graph's dynamic position. PLE
    // and attention see the same value without a second host transfer.
    uploaded_.wait();
    packet_.data<int>()[0]=pos;
    auto* indices=packet_.data<int>()+1;
    auto tail=pos ? tail_ : std::array{-1,-1};
    previous_=tail[1];
    for (int i=0;i<n;++i) {
        const int id=ids[i];
        if (id<0 || id>=vocab) throw std::out_of_range("invalid STQ input token");
        indices[i]=id;
        const auto rows=index_.ple_rows(std::array{tail[0],tail[1],id});
        std::copy(rows.begin(),rows.end(),indices+n+16*i);
        tail={tail[1],id};
    }
    tail_=tail;
    // A RAM-resident table sends only selected compressed rows. Remap
    // indices into two contiguous slices for the same device decoders.
    const auto* tokens=tables_.data();
    size_t split=token_bytes;
    if (host_) {
        const size_t header=packet_bytes(n,false);
        auto* dst=packet_.data()+header;
        auto gather=[&](const std::byte* table,int* picks,int count,size_t bytes) {
            for (int i=0;i<count;++i) {
                std::memcpy(dst,table+bytes*picks[i],bytes);
                picks[i]=i;
                dst+=bytes;
            }
        };
        gather(host_.get(),indices,n,token_row);
        gather(host_.get()+token_bytes,indices+n,16*n,ple_row);
        tokens=picks_.data()+header;
        split=n*token_row;
    }
    cuda::check(cudaMemcpyAsync(picks_.data(),packet_.data(),packet_bytes(n,bool(host_)),cudaMemcpyHostToDevice,s));
    uploaded_.record(s);
    const auto* picks=position()+1;
    cuda::decode_rows(cuda::Encoding::Q8_0,tokens,residual,width,picks,n,stride,s);
    // One gather per 128-wide PLE head. The CUDA grid's Y axis holds 65535 rows.
    for (int i=0;i<n*16;i+=65535)
        cuda::decode_rows(cuda::Encoding::IQ4_NL,tokens+split,
                          features_.data<float>()+i*128,128,picks+n+i,std::min(65535,n*16-i),128,s);
}

void Input::ple(float* residual,int pos,int rows,cudaStream_t s,const int* device_pos,bool trial) {
    auto* k=keys_.data<float>();
    auto* v=values_.data<float>();
    weights_.mul("blk.1.ple_key.weight",features_.data<float>(),k,rows,s);
    weights_.mul("blk.1.ple_value.weight",features_.data<float>(),v,rows,s);
    cuda::apply_ple_batch(residual,k,v,weights_.get("blk.1.ple_norm_key.weight"),
        weights_.get("blk.1.ple_norm_query.weight"),weights_.get("blk.1.ple_norm_conv.weight"),
        weights_.raw("blk.1.ple_conv1d.weight"),ring_.data<float>(),pos,rows,s,
        device_pos,trial ? undo_.data<float>() : nullptr,factors_.data<float>());
}

void Input::settle(int pos,std::span<const int> kept,cudaStream_t s,int steps) {
    const int count=int(kept.size());
    if (count==steps) return;
    tail_={count==1 ? previous_ : kept[count-2],kept.back()};
    // Trial rows touch distinct slots of the nine-row PLE ring.
    // Restore only the rejected suffix, splitting once at the ring boundary.
    for (int i=count;i<steps;) {
        const int slot=(pos+i)%9;
        const int rows=std::min(steps-i,9-slot);
        cuda::check(cudaMemcpyAsync(ring_.data<float>()+slot*stride,undo_.data<float>()+i*stride,
                                    rows*stride*sizeof(float),cudaMemcpyDeviceToDevice,s));
        i+=rows;
    }
}

void Input::clear(cudaStream_t s) {
    tail_={-1,-1};
    cuda::check(cudaMemsetAsync(ring_.data(),0,ring_bytes,s));
}

void Input::checkpoint(cudaStream_t s) {
    saved_=tail_;
    cuda::check(cudaMemcpyAsync(backup_.data(),ring_.data(),ring_bytes,cudaMemcpyDeviceToDevice,s));
}

void Input::restore(cudaStream_t s) {
    tail_=saved_;
    cuda::check(cudaMemcpyAsync(ring_.data(),backup_.data(),ring_bytes,cudaMemcpyDeviceToDevice,s));
}
} // namespace ae::stq
