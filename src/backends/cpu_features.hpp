#pragma once

#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif

namespace ae::cpu {
inline bool supports_avx2() {
#if defined(_M_X64) || defined(_M_IX86)
    int regs[4];
    __cpuid(regs,0);
    if (regs[0]<7) return false;
    __cpuidex(regs,1,0);
    constexpr int needed=(1<<27)|(1<<28)|(1<<12); // OSXSAVE + AVX + FMA
    if ((regs[2]&needed)!=needed || (_xgetbv(0)&6)!=6) return false;
    __cpuidex(regs,7,0);
    return (regs[1]&(1<<5))!=0;
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
} // namespace ae::cpu
