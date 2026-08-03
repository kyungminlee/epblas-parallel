/*
 * wgemm_kernel.h — internal kernel surface shared by the two translation
 * units the multifloats (complex double-double / complex64x2) wgemm overlay
 * is split across:
 *
 *   wgemm_serial.cpp    The pure single-thread complex GEMM (no OpenMP).
 *                       Owns ALL the math — scalar + AVX2 SIMD complex
 *                       packers, scalar + SIMD micro-kernels, block policy
 *                       — and the public `wgemm_serial` entry. Called
 *                       directly by the L3 routines that run wgemm trailing
 *                       updates inside their OWN parallel region, and by
 *                       wgemm_ as its serial / nesting delegate.
 *
 *   wgemm_parallel.cpp  The public Fortran entry `wgemm_` — threading
 *                       orchestration only. Delegates to wgemm_serial when
 *                       called from inside a parallel region or on a
 *                       single-thread runtime; otherwise fans the ic loop
 *                       (M axis) across a team, MC capped to the team size,
 *                       with the shared SoA Bp packed cooperatively.
 *
 * Leaf names are wgemm_-prefixed so they keep external linkage without
 * colliding with the other routines' packers/kernels in the same archive.
 */
#ifndef EPBLAS_PARALLEL_MULTIFLOATS_WGEMM_KERNEL_H
#define EPBLAS_PARALLEL_MULTIFLOATS_WGEMM_KERNEL_H

#include <cstddef>
#include <multifloats.h>

using wgemm_T = multifloats::complex64x2;


/* Cache-block sizes (compile-time constants in wgemm_serial.cpp). */
void wgemm_choose_blocks(std::ptrdiff_t *MC, std::ptrdiff_t *KC, std::ptrdiff_t *NC);

/* beta pre-pass: C = beta * C (elementwise). The `_range` form covers columns
 * [j0, j1) only — disjoint per column, so the parallel driver can `omp for`
 * over slices; the full form is `_range(…, 0, n)`. */
void wgemm_beta_prepass(std::ptrdiff_t m, std::ptrdiff_t n, wgemm_T beta,
                        wgemm_T *c, std::ptrdiff_t ldc);
void wgemm_beta_prepass_range(std::ptrdiff_t m, wgemm_T beta,
                              wgemm_T *c, std::ptrdiff_t ldc,
                              std::ptrdiff_t j0, std::ptrdiff_t j1);

/* Scalar (non-SIMD) panel packers + macro kernel. */
void wgemm_pack_A(const wgemm_T *A, std::ptrdiff_t lda,
                  std::ptrdiff_t ic, std::ptrdiff_t pc, std::ptrdiff_t ib, std::ptrdiff_t pb, std::ptrdiff_t ta, wgemm_T *Ap);
void wgemm_pack_B(const wgemm_T *B, std::ptrdiff_t ldb,
                  std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb, wgemm_T *Bp);
/* Column-range form of wgemm_pack_B: columns [j_lo, j_hi) only, each column a
 * disjoint Bp region — for cooperative packing of a shared Bp. */
void wgemm_pack_B_range(const wgemm_T *B, std::ptrdiff_t ldb,
                        std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb, wgemm_T *Bp,
                        std::ptrdiff_t j_lo, std::ptrdiff_t j_hi);
void wgemm_inner_kernel(std::ptrdiff_t ib, std::ptrdiff_t jb, std::ptrdiff_t pb, wgemm_T alpha,
                        const wgemm_T *Ap, const wgemm_T *Bp,
                        wgemm_T *C, std::ptrdiff_t ldc);

#ifdef MBLAS_SIMD_DD
/* SIMD panel width W = simd_fast::NR * WGEMM_SIMD_NR_PAN (runtime accessor so
 * the parallel driver can size the SoA Bp pad without the SIMD headers). */
std::ptrdiff_t wgemm_simd_pack_W(void);
/* Row-tile height MR of the SIMD micro-kernel (compile-time WGEMM_SIMD_MR),
 * exposed so the parallel driver's MC cap can stay MR-aligned. */
std::ptrdiff_t wgemm_simd_MR(void);
/* Complex SoA pack of B (re/im hi/lo split) + templated AVX2 kernel. */
void wgemm_pack_B_soa_complex(const wgemm_T *B, std::ptrdiff_t ldb,
                              std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb,
                              double *Bp_rh, double *Bp_rl,
                              double *Bp_ih, double *Bp_il);
/* Panel-range form of wgemm_pack_B_soa_complex: W-wide panels
 * [panel_lo, panel_hi) only, each panel a disjoint region of all four SoA
 * arrays — for cooperative packing of a shared SoA Bp. */
void wgemm_pack_B_soa_complex_range(const wgemm_T *B, std::ptrdiff_t ldb,
                                    std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb,
                                    double *Bp_rh, double *Bp_rl,
                                    double *Bp_ih, double *Bp_il,
                                    std::ptrdiff_t panel_lo, std::ptrdiff_t panel_hi);
void wgemm_inner_kernel_simd_complex(std::ptrdiff_t ib, std::ptrdiff_t jb, std::ptrdiff_t pb, wgemm_T alpha,
                                     const wgemm_T *Ap,
                                     const double *Bp_rh, const double *Bp_rl,
                                     const double *Bp_ih, const double *Bp_il,
                                     wgemm_T *C, std::ptrdiff_t ldc);
#endif /* MBLAS_SIMD_DD */

/* Pure single-thread GEMM, by-value ptrdiff_t core (no OpenMP). Shares the
 * ABI of wgemm_core so callers already inside a parallel region (e.g. wtrsm)
 * swap the symbol name only. */
extern "C" void wgemm_serial(
    char transa, char transb,
    std::ptrdiff_t m, std::ptrdiff_t n, std::ptrdiff_t k,
    const wgemm_T *alpha_,
    const wgemm_T *a, std::ptrdiff_t lda,
    const wgemm_T *b, std::ptrdiff_t ldb,
    const wgemm_T *beta_,
    wgemm_T *c, std::ptrdiff_t ldc);

#endif /* EPBLAS_PARALLEL_MULTIFLOATS_WGEMM_KERNEL_H */
