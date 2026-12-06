/*
 * egbmv — kind10 (long double) general band matrix-vector multiply.
 *   y := alpha*A*x + beta*y  or  y := alpha*A^T*x + beta*y
 * Band storage: A(i,j) at AB[(ku + i - j) + j*lda], for max(0,j-ku) <= i <= min(M,j+kl).
 *
 * NoTrans (y := A*x): every OUTPUT row is an independent dot over the row's band,
 * so we GATHER -- each y[i] is accumulated in a register-resident x87 scalar and
 * stored once (y[i] += alpha*s), never the column SCATTER (y[i] += tmp*A per
 * element = read-modify-write to memory) that reference gbmv uses. Keeping the
 * accumulator off memory runs ~2x faster per element on fp80 -- there is no SIMD,
 * so the x87 dependency chain dominates and the per-element RMW store to y is the
 * real cost, not the strided A read (project_x87_accumulator_spill,
 * project_l2_rowgather_scaling). For row i, A(i,j) = a[(KU+i) + j*(lda-1)], so
 * with base = a + (KU+i) and s1 = lda-1 the row is a unit-j dot base[j*s1]*x[j]
 * over j in [max(0,i-KL), min(N,i+KU+1)) -- an anti-diagonal walk of A (the same
 * stride the triangular/symmetric/Hermitian band gathers use). Because x and y
 * are DISTINCT arrays (BLAS forbids gbmv aliasing), the threaded path partitions
 * output rows [lo,hi) with NO scratch, NO reduction, and NO barrier: each thread
 * writes its own y[lo,hi) while reading x globally.
 *
 * Per-output summation order is preserved (ascending j == the column order in
 * which the old scatter accumulated each y[i]), so the serial gather is
 * bit-identical to the old scatter, not merely close.
 *
 * Trans (y := A^T*x) was already a gather over disjoint y[j] and is left as-is
 * (it threads cleanly via the source-level if(use_omp) macro duplication).
 *
 * The serial NoTrans reference is defined inline FIRST; the threaded
 * orchestration is a noinline helper so its bookkeeping does not crowd the serial
 * gather's x87 register allocation (outlining tax).
 */

#include <stddef.h>
#include "../common/blas_char.h"
#include <ctype.h>
#include "../common/epblas_facade.h"
#include "../common/blas_omp.h"
#ifdef _OPENMP
#include <stdlib.h>
#include "../common/blas_alloc.h"
#include <omp.h>
#endif

/* Thread-entry threshold = measured break-even where par4 < par1 (forking beats
 * our own serial gather). The register-resident serial NoTrans gather is fast, so
 * threading only pays once the output-row count amortizes the parallel region's
 * fork/join (+ any strided-x scratch allocation). Calibrated at KL=KU=16: NoTrans first clean
 * all-win at N=256 (p4/p1: 224->1.017 loss, 256->0.980, 320->0.811). The Trans
 * gather shares this threshold (its break-even is ~256-512; the old 64 made it
 * thread far too early, a 1.7-3.2x loss at N=64-128). #ifndef so the calibration
 * probe can force it. */
#ifndef EGBMV_OMP_MIN
#define EGBMV_OMP_MIN 256
#endif
#define EGBMV_MAX_CPUS 256

typedef long double TR;


#define A_(i, j)  a[(size_t)(j) * lda + (i)]

#ifdef _OPENMP
static ptrdiff_t egbmv_n_omp(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                       const TR *restrict a, ptrdiff_t lda,
                       const TR *restrict x, ptrdiff_t incx,
                       TR alpha, TR *restrict y, ptrdiff_t incy);
static ptrdiff_t egbmv_t_omp(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                       const TR *restrict a, ptrdiff_t lda,
                       const TR *restrict x, ptrdiff_t incx,
                       TR alpha, TR *restrict y, ptrdiff_t incy);
#endif

static void egbmv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    ptrdiff_t KL, ptrdiff_t KU,
    const TR *alpha_,
    const TR *restrict a, ptrdiff_t lda,
    const TR *restrict x, ptrdiff_t incx,
    const TR *beta_,
    TR *restrict y, ptrdiff_t incy)
{
    const TR alpha = *alpha_, beta = *beta_;
    const TR zero = 0.0L, one = 1.0L;
    char TRANS = blas_up(trans);
    if (TRANS == 'C') TRANS = 'T';

    if (m == 0 || n == 0 || (alpha == zero && beta == one)) return;

    const ptrdiff_t leny = (TRANS == 'N') ? m : n;
    const ptrdiff_t lenx = (TRANS == 'N') ? n : m;

    if (beta != one) {
        ptrdiff_t iy = (incy < 0) ? -(leny - 1) * incy : 0;
        if (beta == zero) {
            for (ptrdiff_t i = 0; i < leny; ++i) { y[iy] = zero; iy += incy; }
        } else {
            for (ptrdiff_t i = 0; i < leny; ++i) { y[iy] = beta * y[iy]; iy += incy; }
        }
    }
    if (alpha == zero) return;

    const ptrdiff_t s1 = (ptrdiff_t)lda - 1;

    if (TRANS == 'N') {
#ifdef _OPENMP
        /* Cheap inline gate before the noinline call's marshalling, so the serial
         * gather below keeps its unperturbed register allocation (outlining tax). */
        if (m >= EGBMV_OMP_MIN && blas_omp_max_threads() > 1
            && egbmv_n_omp(m, n, KL, KU, a, lda, x, incx, alpha, y, incy))
            return;
#endif
        /* Serial NoTrans row-gather: y[i] = alpha * Σ_j A(i,j)*x[j], accumulated
         * in a register-resident x87 scalar. A(i,j) = base[j*s1], base = a+(KU+i),
         * an lda-1 anti-diagonal walk; j ranges over row i's band. */
        if (incx == 1 && incy == 1) {
            for (ptrdiff_t i = 0; i < m; ++i) {
                const ptrdiff_t j_lo = (i - KL > 0) ? (i - KL) : 0;
                const ptrdiff_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
                const TR *base = a + (KU + i);
                TR s = zero;
                for (ptrdiff_t j = j_lo; j < j_hi; ++j) s += base[(ptrdiff_t)j * s1] * x[j];
                y[i] += alpha * s;
            }
        } else {
            const ptrdiff_t ix0 = (incx < 0) ? -(ptrdiff_t)(lenx - 1) * incx : 0;
            const ptrdiff_t iy0 = (incy < 0) ? -(ptrdiff_t)(leny - 1) * incy : 0;
            for (ptrdiff_t i = 0; i < m; ++i) {
                const ptrdiff_t j_lo = (i - KL > 0) ? (i - KL) : 0;
                const ptrdiff_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
                const TR *base = a + (KU + i);
                TR s = zero;
                ptrdiff_t xx = ix0 + (ptrdiff_t)j_lo * incx;
                for (ptrdiff_t j = j_lo; j < j_hi; ++j) { s += base[(ptrdiff_t)j * s1] * x[xx]; xx += incx; }
                y[iy0 + (ptrdiff_t)i * incy] += alpha * s;
            }
        }
    } else if (incx == 1 && incy == 1) {
        const bool use_omp = (n >= EGBMV_OMP_MIN && blas_omp_should_thread());
        /* Branch on use_omp in C source — `if(use_omp)` on the pragma
         * still outlines (see Addendum 16). */
#define EGBMV_T_BODY                                                         \
        for (ptrdiff_t j = 0; j < n; ++j) {                                        \
            TR s = zero;                                                      \
            const ptrdiff_t i_lo = (j - KU > 0) ? (j - KU) : 0;                    \
            const ptrdiff_t i_hi = (j + KL + 1 < m) ? (j + KL + 1) : m;            \
            const ptrdiff_t k = KU - j;                                            \
            for (ptrdiff_t i = i_lo; i < i_hi; ++i) s += A_(k + i, j) * x[i];      \
            y[j] += alpha * s;                                               \
        }
        if (use_omp) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            EGBMV_T_BODY
        } else {
            EGBMV_T_BODY
        }
#undef EGBMV_T_BODY
    } else {
#ifdef _OPENMP
        /* Thread the strided Trans gather too (the contiguous Trans path above
         * already threads). Each y[j] is a disjoint dot over column j, so it
         * partitions over j with no race; strided x is gathered to contiguous. */
        if (n >= EGBMV_OMP_MIN && blas_omp_max_threads() > 1
            && egbmv_t_omp(m, n, KL, KU, a, lda, x, incx, alpha, y, incy))
            return;
#endif
        /* Strided Trans gather (serial). Split the column loop at
         * jlim = min(n, m+KU): columns j >= m+KU have an EMPTY band range
         * (i_lo = j-KU >= m >= i_hi), and the pointer-end dot below would
         * compute cend BEFORE col and walk off the array. Guarding inside
         * the loop (cmov clamp or `if (blen > 0)`) costs ~10-13% on the
         * tuned strided-Trans cells by perturbing the per-column setup
         * codegen, so instead keep the hot body textually unchanged and
         * only let it see j < jlim, where i_lo < i_hi is guaranteed
         * (j < m+KU and m >= 1 give both j-KU < m and j+KL+1 >= 1). A cold
         * tail loop handles the empty columns bit-exactly (netlib still
         * does y(jy) += alpha*0 there, which can flip -0 to +0). */
        ptrdiff_t kx = (incx < 0) ? -(lenx - 1) * incx : 0;
        ptrdiff_t ky = (incy < 0) ? -(leny - 1) * incy : 0;
        ptrdiff_t jy = ky;
        const ptrdiff_t jlim = (n < m + KU) ? n : (m + KU);
        for (ptrdiff_t j = 0; j < jlim; ++j) {
            TR s = zero;
            ptrdiff_t ix = kx;
            const ptrdiff_t i_lo = (j - KU > 0) ? (j - KU) : 0;
            const ptrdiff_t i_hi = (j + KL + 1 < m) ? (j + KL + 1) : m;
            const ptrdiff_t k = KU - j;
            /* Hoist column to a running pointer so the contiguous A read is one
             * `*col++` (single IV) instead of recomputing A_(k+i,j) each row,
             * which ptrdiff_t indexing strength-reduces into a redundant IV
             * (project_ptrdiff_conversion_regressors, Class-B). Terminate on
             * col==cend (pointer doubles as the counter) instead of an index
             * i<i_hi: with the extra strided-x IV gcc otherwise keeps i live as
             * a THIRD induction variable (inc+cmp), one uop/element over the
             * gfortran reference's 2-IV loop — the whole deterministic ~2% on
             * the strided-Trans cells (T/x2,x-1). Same ascending summation
             * order, bit-identical. */
            const TR *col = &A_(k + i_lo, j);
            const TR *const cend = col + (i_hi - i_lo);
            const TR *xp = &x[ix];
            for (; col != cend; ++col) {
                s += *col * *xp;
                xp += incx;
            }
            y[jy] += alpha * s;
            jy += incy;
            if (j >= KU) kx += incx;
        }
        /* Empty-band tail columns (j >= m+KU, only when n > m+KU): the dot
         * is an empty sum, but netlib still adds alpha*0 to y(jy). kx no
         * longer matters (no further reads of x), so only jy advances. */
        for (ptrdiff_t j = jlim; j < n; ++j) {
            y[jy] += alpha * zero;
            jy += incy;
        }
    }
}

#ifdef _OPENMP
/* Row-partitioned NoTrans gather kernel: compute y[i] for i in [lo,hi) as a
 * register-resident band dot reading x (contiguous logical order) and adding
 * alpha*s into the already-beta-scaled y[i*incy]. Same gather as the serial path.
 * Output rows partition across threads with no cross-thread write dependence --
 * no scratch, no zero-fill, no reduction, no barrier (x and y distinct). */
static void gbmv_n_rowgather(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                             ptrdiff_t lo, ptrdiff_t hi,
                             const TR *restrict a, ptrdiff_t lda,
                             const TR *restrict x, TR alpha,
                             TR *restrict y, ptrdiff_t incy)
{
    const ptrdiff_t s1 = lda - 1;
    for (ptrdiff_t i = lo; i < hi; ++i) {
        ptrdiff_t j_lo = (i - kl > 0) ? (i - kl) : 0;
        ptrdiff_t j_hi = (i + ku + 1 < n) ? (i + ku + 1) : n;
        const TR *base = a + (ku + i);
        TR s = 0.0L;
        for (ptrdiff_t j = j_lo; j < j_hi; ++j) s += base[j * s1] * x[j];
        y[i * incy] += alpha * s;
    }
}

/* Threaded NoTrans general band matvec. Each thread owns a disjoint output-row
 * range [lo,hi): it gathers y[lo,hi) reading x. No cross-thread data dependence
 * (x and y distinct) -- no barrier, no scratch beyond the strided-x gather
 * buffer. Returns 1 if handled, 0 to fall back. Carved out (noinline) so its
 * bookkeeping does not pressure the serial gather's x87 allocation. */
__attribute__((noinline)) static ptrdiff_t egbmv_n_omp(
    ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
    const TR *restrict a, ptrdiff_t lda,
    const TR *restrict x, ptrdiff_t incx,
    TR alpha, TR *restrict y, ptrdiff_t incy)
{
    if (m < EGBMV_OMP_MIN || !blas_omp_should_thread())
        return 0;
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads > EGBMV_MAX_CPUS) nthreads = EGBMV_MAX_CPUS;

    /* Negative-increment base adjustment so x[i*incx], y[i*incy] walk logically.
     * lenx = n (NoTrans reads N elements of x), leny = m (writes M of y). */
    if (incx < 0) x -= (ptrdiff_t)(n - 1) * incx;
    if (incy < 0) y -= (ptrdiff_t)(m - 1) * incy;

    /* Gather strided x to contiguous (logical order) so the inner dot is unit
     * stride; y is written disjointly per thread in place. */
    const TR *xptr = x;
    TR *xbuf = NULL;
    if (incx != 1) {
        xbuf = (TR *)blas_scratch_acquire((size_t)n * sizeof(TR));
        for (ptrdiff_t i = 0; i < n; ++i) xbuf[i] = x[(ptrdiff_t)i * incx];
        xptr = xbuf;
    }

    #pragma omp parallel num_threads(nthreads)
    {
        ptrdiff_t tid = blas_omp_thread_num();
        ptrdiff_t lo = blas_part_bound(m, tid, blas_omp_num_threads());
        ptrdiff_t hi = blas_part_bound(m, tid + 1, blas_omp_num_threads());
        gbmv_n_rowgather(m, n, kl, ku, lo, hi, a, lda, xptr, alpha, y, (ptrdiff_t)incy);
    }

    blas_scratch_release(xbuf);
    return 1;
}

/* Column-partitioned Trans gather kernel: y[j] = alpha * Σ_i A(i,j)*x[i] for j
 * in [lo,hi), the column read as one running pointer. Output columns partition
 * across threads with no cross-thread write dependence (x and y distinct). */
static void gbmv_t_colgather(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                             ptrdiff_t lo, ptrdiff_t hi,
                             const TR *restrict a, ptrdiff_t lda,
                             const TR *restrict x, TR alpha,
                             TR *restrict y, ptrdiff_t incy)
{
    for (ptrdiff_t j = lo; j < hi; ++j) {
        const ptrdiff_t i_lo = (j - ku > 0) ? (j - ku) : 0;
        const ptrdiff_t i_hi = (j + kl + 1 < m) ? (j + kl + 1) : m;
        const ptrdiff_t k = ku - j;
        const TR *col = &A_(k + i_lo, j);
        TR s = 0.0L;
        for (ptrdiff_t i = i_lo; i < i_hi; ++i) s += *col++ * x[i];
        y[j * incy] += alpha * s;
    }
}

/* Threaded Trans general band matvec (strided x and/or y). Each thread owns a
 * disjoint output-column range [lo,hi): it writes y[lo,hi) reading x. No
 * cross-thread dependence (x and y distinct) -- no barrier, no scratch beyond
 * the strided-x gather buffer. Returns 1 if handled, 0 to fall back. Trans reads
 * M elements of x and writes N of y. */
__attribute__((noinline)) static ptrdiff_t egbmv_t_omp(
    ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
    const TR *restrict a, ptrdiff_t lda,
    const TR *restrict x, ptrdiff_t incx,
    TR alpha, TR *restrict y, ptrdiff_t incy)
{
    if (n < EGBMV_OMP_MIN || !blas_omp_should_thread())
        return 0;
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads > EGBMV_MAX_CPUS) nthreads = EGBMV_MAX_CPUS;

    if (incx < 0) x -= (ptrdiff_t)(m - 1) * incx;
    if (incy < 0) y -= (ptrdiff_t)(n - 1) * incy;

    const TR *xptr = x;
    TR *xbuf = NULL;
    if (incx != 1) {
        xbuf = (TR *)blas_scratch_acquire((size_t)m * sizeof(TR));
        for (ptrdiff_t i = 0; i < m; ++i) xbuf[i] = x[(ptrdiff_t)i * incx];
        xptr = xbuf;
    }

    #pragma omp parallel num_threads(nthreads)
    {
        ptrdiff_t tid = blas_omp_thread_num();
        ptrdiff_t lo = blas_part_bound(n, tid, blas_omp_num_threads());
        ptrdiff_t hi = blas_part_bound(n, tid + 1, blas_omp_num_threads());
        gbmv_t_colgather(m, n, kl, ku, lo, hi, a, lda, xptr, alpha, y, (ptrdiff_t)incy);
    }

    blas_scratch_release(xbuf);
    return 1;
}
#endif /* _OPENMP */

EPBLAS_FACADE_GBMV(egbmv, TR)

#undef A_
