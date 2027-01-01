#include "matrix_int8.hpp"

namespace ae::flash::detail {
namespace {
bool packed_shape(unsigned cols,unsigned rows) {
    return cols && cols<=4*width && cols%32==0 && rows && rows<=max_rows;
}
}

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
std::optional<PackedInput> pack_int8_avx2(const float*,unsigned,unsigned);
void rows_int8_avx2(const Projection&,unsigned,unsigned,const PackedInput&,float*);
#endif

// Keep capability detection and the unsupported path outside the ISA-specific
// translation unit. In particular, AVX2 does not imply F16C on every CPU.
bool int8_supported() {
    static const bool supported=[] {
#if defined(_M_X64) || defined(_M_IX86)
        if (!cpu::supports_avx2()) return false;
        int regs[4];
        __cpuid(regs,1);
        return (regs[2]&(1<<29))!=0;
#elif defined(__x86_64__) || defined(__i386__)
        return cpu::supports_avx2() && __builtin_cpu_supports("f16c");
#else
        return false;
#endif
    }();
    return supported;
}

bool int8_codec(const Codec& c) {
    // Do not accept a synthetic Codec with a matching name but different layout.
    const auto d=c.decode;
    if (d!=quant::iq2_s && d!=quant::iq3_s && d!=quant::iq3_xxs &&
        d!=quant::iq4_xs && d!=quant::iq4_nl && d!=quant::q2_0 &&
        d!=quant::q6_k && d!=quant::q8_0) return false;
    for (const auto& native:quant::codecs)
        if (c.name==native.name && c.width==native.width &&
            c.bytes==native.bytes && d==native.decode) return true;
    return false;
}

std::optional<PackedInput> pack_int8(const float* x,unsigned cols,unsigned rows) {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    if (x && packed_shape(cols,rows) && int8_supported()) return pack_int8_avx2(x,cols,rows);
#else
    (void)x; (void)cols; (void)rows;
#endif
    return std::nullopt;
}

void rows_int8(const Projection& p,unsigned lo,unsigned hi,const PackedInput& a,float* y) {
    if (!int8_supported() || !int8_codec(p.code) || p.cols!=a.cols ||
        !packed_shape(a.cols,a.rows) || p.cols%p.code.width ||
        a.blocks.size()!=size_t(a.cols/32)*a.rows || lo>hi || hi>p.out ||
        (lo!=hi && (!p.data || !y)))
        throw std::invalid_argument("invalid INT8 projection");
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    if (lo!=hi) rows_int8_avx2(p,lo,hi,a,y);
#endif
}
}
