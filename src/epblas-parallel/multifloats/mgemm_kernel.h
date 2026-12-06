/*
 * mgemm_kernel.h — internal kernel surface shared by the two translation
 * units the multifloats (double-double / float64x2) mgemm overlay is split
 * across:
 *
 *   mgemm_serial.cpp    The pure single-thread GEMM (no OpenMP). Owns ALL
 *                       the math — scalar + SIMD packers, scalar + SIMD
 *                       micro-kernels, block-size policy — and the public
 *                       `mgemm_serial` entry. Called directly by the L3
 *                       routines (msyrk/msymm/msyr2k/mtrmm/mtrsm, and the
 *                       w* twins) that run mgemm trailing updates inside
 *                       their OWN parallel region, and by mgemm_ as its
 *                       serial branch / nesting delegate.
 *
 *   mgemm_parallel.cpp  The public Fortran entry `mgemm_` — threading
 *                       orchestration only. Delegates to mgemm_serial when
 *                       called from inside a parallel region (the nested
 *                       case — previously handled implicitly by OpenMP's
 *                       default-off nested parallelism collapsing the inner
 *                       team to one thread; now an explicit serial call,
 *                       matching kind10/kind16 and avoiding team-of-1
 *                       churn); otherwise fans the ic loop (M axis) across
 *                       a team, MC capped to the team size, with the shared
 *                       Bp packed cooperatively.
 *
 * Everything here is internal to the overlay. `mgemm_serial` takes its trans
 * chars and dimensions by value (ptrdiff_t) and alpha/beta by pointer; it is
 * not a Fortran entry, and callers already inside a parallel region call it
 * directly. Leaf names are mgemm_-prefixed so they keep
 * external linkage without colliding with the other routines' packers/kernels
 * in the same archive.
 */
#ifndef EPBLAS_PARALLEL_MULTIFLOATS_MGEMM_KERNEL_H
#define EPBLAS_PARALLEL_MULTIFLOATS_MGEMM_KERNEL_H

#include <cstddef>
#include <multifloats.h>

using mgemm_T = multifloats::float64x2;


/* Cache-block sizes (compile-time constants in mgemm_serial.cpp). */
void mgemm_choose_blocks(std::ptrdiff_t *MC, std::ptrdiff_t *KC, std::ptrdiff_t *NC);

/* beta pre-pass: C = beta * C (elementwise). The `_range` form covers columns
 * [j0, j1) only — disjoint per column, so the parallel driver can `omp for`
 * over slices; the full form is `_range(…, 0, n)`. */
void mgemm_beta_prepass(std::ptrdiff_t m, std::ptrdiff_t n, mgemm_T beta,
                        mgemm_T *c, std::ptrdiff_t ldc);
void mgemm_beta_prepass_range(std::ptrdiff_t m, mgemm_T beta,
                              mgemm_T *c, std::ptrdiff_t ldc,
                              std::ptrdiff_t j0, std::ptrdiff_t j1);

/* Scalar (non-SIMD) panel packers + macro kernel. */
void mgemm_pack_A(const mgemm_T *A, std::ptrdiff_t lda,
                  std::ptrdiff_t ic, std::ptrdiff_t pc, std::ptrdiff_t ib, std::ptrdiff_t pb, std::ptrdiff_t ta, mgemm_T *Ap);
void mgemm_pack_B(const mgemm_T *B, std::ptrdiff_t ldb,
                  std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb, mgemm_T *Bp);
/* Column-range form of mgemm_pack_B: columns [j_lo, j_hi) only, each column a
 * disjoint Bp region — for cooperative packing of a shared Bp. */
void mgemm_pack_B_range(const mgemm_T *B, std::ptrdiff_t ldb,
                        std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb, mgemm_T *Bp,
                        std::ptrdiff_t j_lo, std::ptrdiff_t j_hi);
void mgemm_inner_kernel(std::ptrdiff_t ib, std::ptrdiff_t jb, std::ptrdiff_t pb, mgemm_T alpha,
                        const mgemm_T *Ap, const mgemm_T *Bp,
                        mgemm_T *C, std::ptrdiff_t ldc);

#ifdef MBLAS_SIMD_DD
/* SIMD panel width W = simd_fast::NR * MGEMM_SIMD_NR_PAN (runtime accessor so
 * the parallel driver can size the SoA Bp pad without pulling in the SIMD
 * headers). */
std::ptrdiff_t mgemm_simd_pack_W(void);
/* Row-tile height MR of the SIMD micro-kernel (compile-time MGEMM_SIMD_MR),
 * exposed so the parallel driver's MC cap can stay MR-aligned. */
std::ptrdiff_t mgemm_simd_MR(void);
/* SoA pack of B (hi/lo split) + templated AVX2 micro-kernel wrapper. */
void mgemm_pack_B_soa(const mgemm_T *B, std::ptrdiff_t ldb,
                      std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb,
                      double *Bp_hi, double *Bp_lo);
/* Panel-range form of mgemm_pack_B_soa: W-wide panels [panel_lo, panel_hi)
 * only, each panel a disjoint Bp_hi/Bp_lo region — for cooperative packing of
 * a shared SoA Bp. */
void mgemm_pack_B_soa_range(const mgemm_T *B, std::ptrdiff_t ldb,
                            std::ptrdiff_t pc, std::ptrdiff_t jc, std::ptrdiff_t pb, std::ptrdiff_t jb, std::ptrdiff_t tb,
                            double *Bp_hi, double *Bp_lo,
                            std::ptrdiff_t panel_lo, std::ptrdiff_t panel_hi);
void mgemm_inner_kernel_simd(std::ptrdiff_t ib, std::ptrdiff_t jb, std::ptrdiff_t pb, mgemm_T alpha,
                             const mgemm_T *Ap,
                             const double *Bp_hi, const double *Bp_lo,
                             mgemm_T *C, std::ptrdiff_t ldc);
#endif /* MBLAS_SIMD_DD */

/* Pure single-thread GEMM — by-value ptrdiff_t core (NOT a Fortran entry).
 * Called directly by the L3 routines' trailing updates and by mgemm_core. */
extern "C" void mgemm_serial(
    char transa, char transb,
    std::ptrdiff_t m, std::ptrdiff_t n, std::ptrdiff_t k,
    const mgemm_T *alpha_,
    const mgemm_T *a, std::ptrdiff_t lda,
    const mgemm_T *b, std::ptrdiff_t ldb,
    const mgemm_T *beta_,
    mgemm_T *c, std::ptrdiff_t ldc);

#endif /* EPBLAS_PARALLEL_MULTIFLOATS_MGEMM_KERNEL_H */
