#include "fixture.hpp"
#include "block_error.hpp"
#include <charconv>
#include "flash/quant.hpp"
#include "model/container.hpp"
#include <fstream>
#include <filesystem>
#include <string>

namespace {
using namespace quant_probe;
void verify(Format format,const std::filesystem::path& path,std::uint32_t seed) {
    Fixture fixture(format);
    require(!std::filesystem::exists(std::filesystem::symlink_status(path)),"refusing to overwrite fixture");
    {
        std::ofstream out(path,std::ios::binary);
        auto put=[&](auto value){ out.write(reinterpret_cast<const char*>(&value),sizeof value); };
        constexpr std::string_view key="synthetic.experts";
        out<<"GGUF";
        put(std::uint32_t(3)); put(std::uint64_t(1)); put(std::uint64_t(0));
        put(std::uint64_t(key.size())); out<<key;
        put(std::uint32_t(3));
        for (auto dim : {cols,rows,slots}) put(std::uint64_t(dim));
        put(std::uint32_t(layout(format).gguf_id));
        put(std::uint64_t(0));
        out<<std::string((32-std::uint64_t(out.tellp())%32)%32,'\0');
        out.write(reinterpret_cast<const char*>(fixture.encoded.data()),fixture.encoded.size());
        require(out.good(),"failed to write fixture");
    }
    const auto file=ae::inspect(path);
    const auto& tensor=file.at("synthetic.experts");
    require(tensor.type==name(format) && tensor.dims==std::vector<std::uint64_t>{cols,rows,slots}
        && tensor.bytes==fixture.encoded.size() && tensor.offset%32==0,"GGUF descriptor mismatch");
    std::vector<Byte> packed(tensor.bytes);
    std::ifstream in(path,std::ios::binary);
    in.seekg(tensor.offset);
    in.read(reinterpret_cast<char*>(packed.data()),packed.size());
    require(in.good() && packed==fixture.encoded,"GGUF payload mismatch");
    std::vector<float> decoded(fixture.decoded.size());
    const auto codec=std::ranges::find(ae::flash::quant::codecs,std::string_view(name(format)),&ae::flash::quant::Codec::name);
    require(codec!=std::end(ae::flash::quant::codecs) && codec->width==256 &&
        codec->bytes==unsigned(bytes(format)),"CPU codec geometry mismatch");
    const auto decode=codec->decode;
    for (int i=0;i<int(decoded.size()/256);++i) decode(packed.data()+i*bytes(format),decoded.data()+i*256);
    if (format==Format::IQ3_S || format==Format::IQ3_XXS) {
        block_probe(format,fixture,decoded,seed);
        hand_check(format,decode);
    }
    Metrics dequant;
    for (std::size_t i=0;i<decoded.size();++i) dequant.exact(decoded[i],fixture.decoded[i]);
    dequant.report(name(format),"CPU GGUF dequant (bank row, column)",cols);
    packed[layout(format).mutation]^=1;
    std::array<float,256> changed{};
    decode(packed.data(),changed.data());
    Metrics negative;
    for (unsigned i=0;i<changed.size();++i) negative.exact(changed[i],fixture.decoded[i]);
    require(!negative.valid && negative.first==0,"payload mutation escaped comparison");
    Metrics arithmetic;
    for (int t=0;t<8;++t)
        for (int r=0;r<slots*rows;++r) {
            const auto ref=dot(fixture.decoded.data()+r*cols,fixture.inputs.data()+t*cols);
            const auto result=dot(decoded.data()+r*cols,fixture.inputs.data()+t*cols);
            arithmetic.projection(result.warp,ref,t*slots*rows+r);
        }
    arithmetic.report(name(format),"CPU warp FMA vs FP64 (token, bank row)",slots*rows);
}
}
int main(int argc,char** argv) try {
    require(argc==2 || argc==3,"usage: quant_probe DIRECTORY [SEED]");
    std::uint32_t seed=4721;
    if (argc==3) {
        std::string_view text(argv[2]);
        auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),seed);
        require(ec==std::errc{} && end==text.data()+text.size(),"seed must be a uint32 decimal integer");
    }
    block_metric_check();
    std::cout<<"block_dot seed="<<seed<<" coordinates=(input,expert_id,row,block)\n";
    for (auto f : formats)
        verify(f,std::filesystem::path(argv[1])/("synthetic-"+std::string(name(f))+".gguf"),seed);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
