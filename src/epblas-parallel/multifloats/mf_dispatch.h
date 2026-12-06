/*
 * mf_dispatch.h — runtime CPU dispatch for the multifloats DD-SIMD kernels.
 *
 * The library is built at a portable baseline -march (e.g. sandybridge) so a
 * single shipped binary runs on pre-Haswell CPUs. The AVX2/FMA double-double
 * SIMD kernels are still COMPILED IN: the SIMD functions in the routine files
 * and the bodies of the intrinsic primitive headers (mf_simd_fast.h /
 * mf_simd_exact.h / mf_kernels.h) are bracketed by `#pragma GCC push_options` /
 * `#pragma GCC target("avx2,fma")` / `#pragma GCC pop_options`, so the AVX2/FMA
 * intrinsics compile even when the library's baseline -march is a pre-Haswell
 * ISA.
 *
 * The SIMD path is ENTERED only behind mf_have_avx2_fma(): on Haswell-or-newer
 * the fast DD-SIMD kernels run; on Sandybridge/Ivy Bridge the CPU takes the
 * scalar fallback and never executes an AVX2/FMA instruction. One binary is
 * therefore both Sandybridge-safe and Haswell-fast.
 *
 * Non-x86 builds: mf_have_avx2_fma() is a compile-time false, so with
 * MBLAS_SIMD_DD undefined the SIMD bodies compile out and only the scalar path
 * remains.
 */
#pragma once

#include <stdbool.h>

#if defined(__x86_64__) || defined(_M_X64)
#  ifdef __cplusplus
extern "C" {
#  endif
/* Cached CPUID probe: true iff the running CPU has both AVX2 and FMA. */
bool mf_have_avx2_fma(void);
#  ifdef __cplusplus
}
#  endif
#else
static inline bool mf_have_avx2_fma(void) { return false; }
#endif
