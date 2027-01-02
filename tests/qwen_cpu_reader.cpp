#include "execution/qwen_cpu_reader.hpp"
#include "execution/qwen.hpp"
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace ae;
using namespace ae::qwen;
void check(bool ok,const char* text) { if (!ok) throw std::runtime_error(text); }
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid reader request accepted");
}
struct Files {
    std::filesystem::path a,b;
    explicit Files(std::filesystem::path path):a(std::move(path)),b(a.string()+".part2") {}
    ~Files() { std::error_code e; std::filesystem::remove(a,e); std::filesystem::remove(b,e); }
};
void write(const std::filesystem::path& path,std::span<const std::uint8_t> bytes) {
    std::ofstream f(path,std::ios::binary|std::ios::trunc); f.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    if (!f) throw std::runtime_error("cannot write test weights");
}
template<class T,std::size_t N> void put(std::vector<std::uint8_t>& file,std::size_t offset,std::span<T,N> data) {
    std::memcpy(file.data()+offset,data.data(),data.size_bytes());
}
}
int main(int argc,char** argv) try {
    check(argc==2,"fixture path required");
    Files files(argv[1]);
    Model model;
    model.parts.resize(2);
    auto& first=model.parts[0]; first.path=files.a;
    auto& second=model.parts[1]; second.path=files.b;
    constexpr std::size_t emb_offset=128,ple_offset=emb_offset+2*2048*sizeof(float);
    first.tensors={
        {"matrix",{3,4},"F32",7,48},
        {"expert",{3,2,2},"F32",64,48},
        {"scalar_head",{3},"F32",116,12},
        {"embedding",{2048,2},"F32",emb_offset,2*2048*sizeof(float)},
        {"per_layer_token_embd.weight",{128,16},"Q8_0",ple_offset,16*136}
    };
    second.tensors={{"norm",{4},"BF16",3,8}};
    std::vector<std::uint8_t> raw(ple_offset+16*136);
    const std::array<float,12> matrix{1,2,3,4,5,6,7,8,9,10,11,12};
    const std::array<float,12> expert{1,0,0,0,1,0,0,0,2,3,0,0};
    const std::array<float,3> score{2,3,4};
    put(raw,7,std::span(matrix)); put(raw,64,std::span(expert)); put(raw,116,std::span(score));
    std::vector<float> embeddings(4096);
    for (std::size_t i=0;i<embeddings.size();++i) embeddings[i]=float(i%29);
    put(raw,emb_offset,std::span<const float>(embeddings));
    // PLE each head's row is a constant token-specific Q8 decode; exact 1/2
    // scale, with each row distinct to catch row order and endian mistakes.
    for (std::size_t row=0;row<16;++row) for (std::size_t block=0;block<4;++block) {
        auto* at=raw.data()+ple_offset+row*136+block*34;
        at[0]=0; at[1]=0x38;
        std::fill_n(at+2,32,std::uint8_t(row+1));
    }
    write(files.a,raw);
    std::vector<std::uint8_t> other(11);
    const std::array<std::uint16_t,4> norm{0x3f80,0x4000,0xbf80,0x3f00};
    put(other,3,std::span(norm)); write(files.b,other);
    CpuTensor w{&first,&first.tensors[0],12,48,0};
    CpuTensor ex{&first,&first.tensors[1],12,24,CpuTensor::not_core,0}, sr{&first,&first.tensors[2],12,12};
    CpuTensor emb{&first,&first.tensors[3],2048*4,2*2048*4};
    CpuTensor nv{&second,&second.tensors[0],8,8,48};
    std::array<int,16> bases{},sizes{};
    for (int i=0;i<16;++i) { bases[i]=i; sizes[i]=1; }
    PleIndex index(0,{1,2,3},bases,sizes,16);
    // Force one weight row per stripe. Multi-row output must preserve stride.
    std::array<std::uint8_t,13> packed{};
    CpuWeightReader reader(model,packed);
    const std::array<float,6> input{1,2,3,2,0,1};
    std::array<float,8> output{};
    reader.project(w,2,input,output);
    const std::array<float,8> expected{14,32,50,68,5,14,23,32};
    check(output==expected,"strided projection mismatch");
    check(reader.stats().file_reads==4 && reader.stats().file_bytes==48,"staging not bounded to one row");
    std::array<float,4> one_expert{};
    reader.project(ex,2,input,one_expert,1);
    check(one_expert==std::array<float,4>{6,3,2,6},"expert slice mismatch");
    std::array<float,2> scores{};
    reader.project(sr,2,input,scores);
    check(scores==std::array<float,2>{20,8},"rank1 shared router mismatch");
    // Deliberately tiny stripe still decodes a BF16 vector on shard2.
    std::array<float,4> decoded{};
    reader.vector(nv,decoded);
    check(decoded==std::array<float,4>{1,2,-1,.5f},"BF16 norm mismatch");
    CpuWeights weights;
    weights.storage.core=56;
    weights.core_tensors={w,nv};
    std::array<std::uint8_t,56> arena{};
    unsigned polls=0; bool cancelled=false;
    try { reader.load_core(weights,arena,[&]{return ++polls==2;}); }
    catch (const LoadCancelled&) { cancelled=true; }
    check(cancelled,"core load did not cancel between stripes");
    const auto before_cancelled_read=reader.stats().file_reads;
    reader.project(w,2,input,output);
    check(reader.stats().file_reads>before_cancelled_read && output==expected,
          "partially filled core was published");
    reader.load_core(weights,arena);
    const auto reads=reader.stats().file_reads;
    output.fill(-99);
    reader.project(w,2,input,output);
    reader.vector(nv,decoded);
    check(output==expected && reader.stats().file_reads==reads &&
          reader.stats().resident_bytes==56,"resident core did not bypass file staging");
    weights.storage.routed=48; weights.routed_tensors={ex};
    std::array<std::uint8_t,48> expert_arena{};
    reader.load_experts(weights,expert_arena);
    const auto expert_reads=reader.stats().file_reads;
    one_expert.fill(-99);
    reader.project(ex,2,input,one_expert,1);
    check(one_expert==std::array<float,4>{6,3,2,6} && reader.stats().file_reads==expert_reads &&
          reader.stats().resident_bytes==80,"resident routed expert did not bypass file staging");
    auto bad=w; bad.row_bytes=8;
    const auto unchanged=output;
    rejects([&]{reader.project(bad,2,input,output);});
    rejects([&]{reader.project(ex,2,input,one_expert,2);});
    rejects([&]{reader.project(w,3,input,output);});
    check(output==unchanged,"invalid projection wrote output");
    // Embedding/PLE table rows use a bounded separate caller stripe and
    // the original PleTable/PleIndex, not a duplicate address algorithm.
    std::vector<std::uint8_t> wide(2048*4);
    CpuWeightReader table_reader(model,wide,nullptr,{},&index);
    const std::array<int,2> ids{1,0};
    std::vector<float> table_out(4096);
    table_reader.embed(emb,ids,table_out);
    check(std::equal(table_out.begin(),table_out.begin()+2048,embeddings.begin()+2048) &&
          std::equal(table_out.begin()+2048,table_out.end(),embeddings.begin()),"sparse embedding row order");
    const auto old=table_out;
    const std::array<int,2> invalid{0,2};
    rejects([&]{table_reader.embed(emb,invalid,table_out);});
    check(table_out==old,"invalid token wrote prior embedding row");
    table_reader.ple_rows(ids,2,table_out);
    for (std::size_t r=0;r<2;++r) for (std::size_t h=0;h<16;++h)
        for (std::size_t c=0;c<128;++c) check(table_out[r*2048+h*128+c]==.5f*float(h+1),"PLE row decode/order");
    check(table_reader.stats().ple_rows==32 && table_reader.stats().ple_hits==0,"unexpected implicit PLE cache");
    std::cout<<"CPU weight reader stripe, resident, expert and PLE checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
