#include "cpu_projection.detail.hpp"
#include "backends/cpu_features.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ae::cpu {
namespace projection_detail {

static std::optional<Format> find_format(std::string_view name) noexcept {
    if (name=="F32") return Format{Kind::F32,1,4,nullptr};
    if (name=="F16") return Format{Kind::F16,1,2,nullptr};
    if (name=="BF16") return Format{Kind::BF16,1,2,nullptr};
    for (const auto& codec:flash::quant::codecs) {
        if (name!=codec.name) continue;
        Kind kind;
        if (name=="Q6_K") kind=Kind::Q6;
        else if (name=="Q8_0") kind=Kind::Q8;
        else if (name=="IQ3_S") kind=Kind::IQ3_S;
        else if (name=="IQ3_XXS") kind=Kind::IQ3_XXS;
        else if (name=="Q4_K") kind=Kind::Q4;
        else if (name=="Q5_K") kind=Kind::Q5;
        else if (name=="IQ4_XS") kind=Kind::IQ4_XS;
        else if (name=="IQ4_NL") kind=Kind::IQ4_NL;
        else return std::nullopt;
        // A new decoder in the shared table does not implicitly become a
        // supported projection. Preserve the bounded block-scratch contract.
        if (!codec.width || codec.width>256 || codec.width%32 || !codec.bytes)
            return std::nullopt;
        return Format{kind,codec.width,codec.bytes,&codec};
    }
    return std::nullopt;
}
Format format(std::string_view name) {
    if (auto f=find_format(name)) return *f;
    throw std::invalid_argument("unsupported CPU projection encoding");
}

static float dense(Kind kind,const Byte* p) {
    if (kind==Kind::F32)
        return std::bit_cast<float>(std::uint32_t(p[0])|(std::uint32_t(p[1])<<8)|
                                     (std::uint32_t(p[2])<<16)|(std::uint32_t(p[3])<<24));
    const auto bits=fp16::read16(p);
    return kind==Kind::F16 ? fp16::scale(bits) : std::bit_cast<float>(std::uint32_t(bits)<<16);
}
static float reduce(float* a) {
    for (unsigned step=16;step;step/=2)
        for (unsigned i=0;i<step;++i) a[i]+=a[i+step];
    return a[0];
}

// Reuse a decoded block for all input rows in a bounded tile. No full
// weight row, activation replica, or model-sized intermediate is needed.
template<unsigned N>
static void scalar_tile(const View& v,std::size_t first,std::size_t last,std::size_t row) {
    const auto& f=v.format;
    for (std::size_t j=first;j<last;++j) {
        float sums[N][32]{};
        float decoded[256];
        const Byte* p=v.weights+j*v.pitch;
        if (f.codec) {
            for (std::size_t k=0;k<v.cols;k+=f.width,p+=f.bytes) {
                f.codec->decode(p,decoded);
                for (unsigned r=0;r<N;++r) {
                    const float* x=v.input+(row+r)*v.cols+k;
                    for (std::size_t q=0;q<f.width;++q)
                        sums[r][q%32]=std::fma(decoded[q],x[q],sums[r][q%32]);
                }
            }
        } else {
            for (std::size_t k=0;k<v.cols;) {
                const auto n=std::min<std::size_t>(32,v.cols-k);
                for (std::size_t q=0;q<n;++q,p+=f.bytes) decoded[q]=dense(f.kind,p);
                for (unsigned r=0;r<N;++r) {
                    const float* x=v.input+(row+r)*v.cols+k;
                    for (std::size_t q=0;q<n;++q) sums[r][q]=std::fma(decoded[q],x[q],sums[r][q]);
                }
                k+=n;
            }
        }
        for (unsigned r=0;r<N;++r) v.output[(row+r)*v.output_stride+j]=reduce(sums[r]);
    }
}
void scalar(const View& v,std::size_t first,std::size_t last) {
    if (v.rows<=4) {
        switch(v.rows) {
            case 1: return scalar_tile<1>(v,first,last,0);
            case 2: return scalar_tile<2>(v,first,last,0);
            case 3: return scalar_tile<3>(v,first,last,0);
            case 4: return scalar_tile<4>(v,first,last,0);
            default: return;
        }
    }
    // As for the SIMD path, keep only one weight row hot across token tiles.
    for (std::size_t j=first;j<last;++j) {
        std::size_t row=0;
        for (;v.rows-row>=4;row+=4) scalar_tile<4>(v,j,j+1,row);
        switch(v.rows-row) {
            case 3: scalar_tile<3>(v,j,j+1,row); break;
            case 2: scalar_tile<2>(v,j,j+1,row); break;
            case 1: scalar_tile<1>(v,j,j+1,row); break;
        }
    }
}
} // namespace projection_detail

namespace {
using projection_detail::View;
using projection_detail::format;
std::size_t multiply(std::size_t a,std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::invalid_argument("CPU projection size overflow");
    return a*b;
}
std::size_t add(std::size_t a,std::size_t b) {
    if (a>std::numeric_limits<std::size_t>::max()-b)
        throw std::invalid_argument("CPU projection size overflow");
    return a+b;
}
bool overlaps(const void* a,std::size_t n,const void* b,std::size_t m) {
    if (!n || !m) return false;
    const auto x=reinterpret_cast<std::uintptr_t>(a), y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y ? y-x<n : x-y<m;
}
void checked_project(ProjectionWeights w,std::size_t rows,std::span<const float> input,
                     std::span<float> output,std::size_t stride,bool exact,
                     std::size_t first,std::size_t last,Workers* workers,Crew crew) {
    const auto f=format(w.encoding);
    if (!w.cols || !w.channels || w.cols%f.width || first>last || last>w.channels ||
        stride<w.channels)
        throw std::invalid_argument("CPU projection shape or range");
    const auto pitch=multiply(w.cols/f.width,f.bytes);
    const auto count=rows ? add(multiply(rows-1,stride),w.channels) : 0;
    if (w.bytes.size()!=multiply(w.channels,pitch) || input.size()!=multiply(rows,w.cols) ||
        (exact ? output.size()!=count : output.size()<count))
        throw std::invalid_argument("CPU projection span length");
    const auto output_bytes=multiply(output.size(),sizeof(float));
    if (overlaps(output.data(),output_bytes,input.data(),multiply(input.size(),sizeof(float))) ||
        overlaps(output.data(),output_bytes,w.bytes.data(),w.bytes.size()))
        throw std::invalid_argument("CPU projection output overlaps input or weights");
    if (workers) {
        if (!crew.end) crew.end=workers->size();
        if (crew.begin>=crew.end || crew.end>workers->size())
            throw std::invalid_argument("CPU projection invalid worker crew");
    } else if (crew.begin || crew.end) {
        throw std::invalid_argument("CPU projection crew without workers");
    }
    if (!rows || first==last) return;
    const View v{f,w.cols,w.channels,pitch,rows,stride,w.bytes.data(),input.data(),output.data()};
    // Dense tail widths are valid but use the portable reference. All
    // admitted compressed block sizes are multiples of 32.
    static const bool simd=cpu::supports_avx2();
    const auto fn=simd && !(w.cols%32) ? projection_detail::avx2 : projection_detail::scalar;
    const auto channels=last-first;
    const auto slots=workers?std::min<std::size_t>(channels,crew.end-crew.begin):1;
    if (slots==1) return fn(v,first,last);
    workers->run([&](unsigned i) {
        const auto j=std::size_t(i-crew.begin), q=channels/slots, r=channels%slots;
        const auto lo=first+j*q+std::min(j,r);
        fn(v,lo,lo+q+(j<r));
    },{crew.begin,crew.begin+unsigned(slots)});
}
} // namespace

bool supports_projection(std::string_view encoding) noexcept {
    return projection_detail::find_format(encoding).has_value();
}

std::size_t projection_row_bytes(std::string_view encoding,std::size_t cols) {
    const auto f=format(encoding);
    if (!cols || cols%f.width) throw std::invalid_argument("partial CPU projection weight block");
    return multiply(cols/f.width,f.bytes);
}

void decode_projection_row(std::string_view encoding,std::span<const std::uint8_t> packed,
                           std::span<float> output) {
    const auto f=format(encoding);
    if (packed.size()!=projection_row_bytes(encoding,output.size()) ||
        overlaps(packed.data(),packed.size(),output.data(),multiply(output.size(),sizeof(float))))
        throw std::invalid_argument("CPU projection decode span length or overlap");
    const auto* p=packed.data();
    for (std::size_t k=0;k<output.size();k+=f.width,p+=f.bytes) {
        if (f.codec) f.codec->decode(p,output.data()+k);
        else output[k]=projection_detail::dense(f.kind,p);
    }
}

void project(ProjectionWeights w,std::size_t rows,std::span<const float> input,
             std::span<float> output,Workers* workers,Crew crew) {
    checked_project(w,rows,input,output,w.channels,true,0,w.channels,workers,crew);
}
void project_channels(ProjectionWeights w,std::size_t rows,std::span<const float> input,
                      std::span<float> output,std::size_t first,std::size_t last,Workers* workers,Crew crew) {
    checked_project(w,rows,input,output,w.channels,true,first,last,workers,crew);
}
void project_strided(ProjectionWeights w,std::size_t rows,std::span<const float> input,
                     std::span<float> output,std::size_t stride,Workers* workers,Crew crew) {
    checked_project(w,rows,input,output,stride,false,0,w.channels,workers,crew);
}
} // namespace ae::cpu
