/*
 * ygbmv — kind10 complex (_Complex long double) general band matrix-vector multiply.
 *   y := alpha*A*x + beta*y, y := alpha*A^T*x + beta*y, or y := alpha*A^H*x + beta*y.
 * Band storage: A(i,j) at AB[(ku + i - j) + j*lda], for max(0,j-ku) <= i <= min(M,j+kl).
 *
 * Complex twin of egbmv. NoTrans (y := A*x, no conjugation) is the simplest gather
 * of the band family: each OUTPUT row is an independent complex dot over the row's
 * band, y[i] = alpha * Σ_j A(i,j)*x[j], accumulated in a register-resident x87
 * complex scalar and stored once -- never the column SCATTER (y[i] += tmp*A per
 * element = complex read-modify-write to memory) the reference uses. Keeping the
 * accumulator off memory runs ~2x faster per element on fp80 (no SIMD; the x87
 * dependency chain dominates and the per-element RMW store to y is the real cost,
 * not the strided A read -- project_x87_accumulator_spill,
 * project_l2_rowgather_scaling). For row i, A(i,j) = a[(KU+i) + j*(lda-1)], so with
 * base = a + (KU+i) and s1 = lda-1 the row is a unit-j dot base[j*s1]*x[j] over
 * j in [max(0,i-KL), min(N,i+KU+1)) -- an lda-1 anti-diagonal walk of A. Because x
 * and y are DISTINCT arrays (BLAS forbids gbmv aliasing), the threaded path
 * partitions output rows [lo,hi) with NO scratch, NO reduction, NO barrier.
 *
 * Per-output summation order is preserved (ascending j == the old scatter's column
 * order), so the serial gather is bit-identical to the old scatter.
 *
 * Trans/ConjTrans (y := A^T*x / A^H*x) were already a gather over disjoint y[j]
 * and are left as-is (now via the source-level if(use_omp) macro duplication, since
 * an `if(use_omp)` clause on the pragma still outlines the loop body).
 *
 * The serial NoTrans reference is inline FIRST; the threaded orchestration is a
 * noinline helper so its bookkeeping does not crowd the serial complex gather's
 * x87 register allocation (the complex accumulator is the one residency risk --
 * verified via gcc -S that it stays resident, no spill).
 */

#include <stddef.h>
#include "../common/blas_char.h"
#include <ctype.h>
#include "../common/epblas_facade.h"
#include "../common/blas_omp.h"
#include <stdlib.h>
#include "../common/blas_alloc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* Thread-entry threshold = measured break-even where par4 < par1. Shared by the
 * NoTrans gather and the Trans/ConjTrans gather. Calibrated at KL=KU=16; the heavy
 * complex band dot amortizes the barrier-free fork early, so it sits far below the
 * real egbmv's 256 (cf. the complex Hermitian yhbmv). #ifndef so the
 * calibration probe can force it.
 * RECALIBRATED 2026-06-07 (was 128): the old break-even predates iomp5 (set
 * under libgomp's fork/join wakeup tax). With iomp5 hot-team reuse the fork is
 * nearly free, so this complex general-band matvec (KL=KU=16 row-gather) threads
 * from N=32. Measured par4/par1 (taskset 0-3, min-of-10): N=32 N/T/C 0.62/0.62/0.58,
 * N=48 ~0.55, N=128 ~0.37, N=256 ~0.31. At N=28 NoTrans only ties (0.98), so 32
 * is the floor where all three shapes win. Bit-exact across thread counts. */
#ifndef YGBMV_OMP_MIN
#define YGBMV_OMP_MIN 32
#endif
#define YGBMV_MAX_CPUS 256

typedef _Complex long double TC;
static inline TC cconj(TC z) { return ~z; }

/* Trans/ConjTrans band dot: TEMP = Σ_{t<cnt} op(A[t])*x[t], op = id (T) or conj (C),
 * over a complex A run (unit stride) and an x run of stride `xstep` complex elements.
 *
 * gcc's _Complex MAC front-loads x then A; gfortran's reference front-loads A then x,
 * which lets its x87 stack layout do the imag combine with NO fxch (the reference's
 * own contiguous loop still spends one). On the short band dot (KL=KU≈16 → ~17-33
 * elts) that operand ordering was the ~5% par/mig gap on the Trans cells and ~3% on
 * the ConjTrans cells (project_x87_accumulator_spill: x87 has no SIMD/FMA, so stack
 * scheduling is the only lever). These hand-scheduled loops adopt the reference's
 * A-first / zero-fxch layout; accumulators stay resident; each element is one complex
 * product + one complex add — bit-identical to the s += op(A[t])*x[t] they replace.
 * Strided x advances by xstep*sizeof(TC) bytes per element, so no gather pass is
 * needed (a gather-to-contiguous copy costs ~as much as the dot it would feed). */
#if defined(__GNUC__) && defined(__x86_64__)
/* Shared body: 4 loads (A-first) + 4 products; the Re/Im combine differs only in two
 * ops between T (Re=P1-P2, Im=P3+P4) and C (Re=P1+P2, Im=P3-P4). sre at st(6). */
#define YGBMV_DOTLOADS                  \
        "fldt (%[a])\n\t"              \
        "fldt 16(%[a])\n\t"            \
        "fldt (%[x])\n\t"             \
        "fldt 16(%[x])\n\t"           \
        "fld %%st(1)\n\t"             \
        "fmul %%st(4),%%st\n\t"        \
        "fld %%st(1)\n\t"             \
        "fmul %%st(4),%%st\n\t"
#define YGBMV_COMB_N                    \
        "fsubrp %%st,%%st(1)\n\t"      \
        "faddp %%st,%%st(6)\n\t"        \
        "fmulp %%st,%%st(3)\n\t"        \
        "fmulp %%st,%%st(1)\n\t"        \
        "faddp %%st,%%st(1)\n\t"        \
        "faddp %%st,%%st(1)\n\t"
#define YGBMV_COMB_C                    \
        "faddp %%st,%%st(1)\n\t"        \
        "faddp %%st,%%st(6)\n\t"        \
        "fmulp %%st,%%st(3)\n\t"        \
        "fmulp %%st,%%st(1)\n\t"        \
        "fsubrp %%st,%%st(1)\n\t"       \
        "faddp %%st,%%st(1)\n\t"
/* The accumulator pair exits in st(0)/st(1) ("=t"/"=u" outputs) rather than
 * through fstpt/fldt memory slots: the band dot is short (~kl+ku+1 elts), so a
 * per-column store-forward round-trip of both accumulators into the y-update
 * was ~5 cyc/column — the whole ~1.7% par/mig gap on the strided-Trans cells
 * (per-MAC cost already ties gfortran: widening the band to kl=ku=64 flips
 * par ahead). gcc consumes st(0)/st(1) directly in the alpha*temp update. */
#define YGBMV_DOT(COMB, ADVX)           \
        "fldz\n\t" "fldz\n\t"          \
        "test %[i],%[i]\n\t" "jle 2f\n\t" \
        ".p2align 5\n\t"               \
        "1:\n\t" YGBMV_DOTLOADS COMB    \
        "add $32,%[a]\n\t" ADVX         \
        "sub $1,%[i]\n\t" "jnz 1b\n\t"  \
        "2:\n\t"
#define YGBMV_DOT_OUT \
        [a] "+r"(a), [x] "+r"(x), [i] "+r"(cnt), [sim] "=t"(sim), [sre] "=u"(sre)
#define YGBMV_DOT_CLOB \
        "st(2)", "st(3)", "st(4)", "st(5)", "st(6)", "st(7)", "cc"

#define YGBMV_DOT_FN(NAME, COMB)                                                \
__attribute__((always_inline))                                                  \
static inline TC NAME(const TC *restrict ap_, const TC *restrict xp_,           \
                      ptrdiff_t cnt) {                                          \
    const long double *a = (const long double *)ap_;                            \
    const long double *x = (const long double *)xp_;                            \
    long double sre, sim;                                                       \
    __asm__ __volatile__ (YGBMV_DOT(COMB, "add $32,%[x]\n\t")                   \
        : YGBMV_DOT_OUT : : YGBMV_DOT_CLOB);                                    \
    return sre + sim * 1.0iL;                                                   \
}
#define YGBMV_DOT_FN_S(NAME, COMB)                                              \
__attribute__((always_inline))                                                  \
static inline TC NAME(const TC *restrict ap_, const TC *restrict xp_,           \
                      ptrdiff_t cnt, ptrdiff_t xstep) {                         \
    const long double *a = (const long double *)ap_;                            \
    const long double *x = (const long double *)xp_;                            \
    long double sre, sim;                                                       \
    __asm__ __volatile__ (YGBMV_DOT(COMB, "add %[xs],%[x]\n\t")                 \
        : YGBMV_DOT_OUT                                                         \
        : [xs] "r"(xstep * (ptrdiff_t)sizeof(TC)) : YGBMV_DOT_CLOB);            \
    return sre + sim * 1.0iL;                                                   \
}
YGBMV_DOT_FN(ygbmv_tdot_n, YGBMV_COMB_N)
YGBMV_DOT_FN(ygbmv_tdot_c, YGBMV_COMB_C)
YGBMV_DOT_FN_S(ygbmv_tdot_n_s, YGBMV_COMB_N)
YGBMV_DOT_FN_S(ygbmv_tdot_c_s, YGBMV_COMB_C)
#undef YGBMV_DOTLOADS
#undef YGBMV_COMB_N
#undef YGBMV_COMB_C
#undef YGBMV_DOT
#undef YGBMV_DOT_OUT
#undef YGBMV_DOT_CLOB
#undef YGBMV_DOT_FN
#undef YGBMV_DOT_FN_S
#else
static inline TC ygbmv_tdot_n(const TC *restrict a, const TC *restrict x, ptrdiff_t cnt)
{ TC s = 0.0L + 0.0Li; for (ptrdiff_t t = 0; t < cnt; ++t) s += a[t] * x[t]; return s; }
static inline TC ygbmv_tdot_c(const TC *restrict a, const TC *restrict x, ptrdiff_t cnt)
{ TC s = 0.0L + 0.0Li; for (ptrdiff_t t = 0; t < cnt; ++t) s += cconj(a[t]) * x[t]; return s; }
static inline TC ygbmv_tdot_n_s(const TC *restrict a, const TC *restrict x, ptrdiff_t cnt, ptrdiff_t xstep)
{ TC s = 0.0L + 0.0Li; for (ptrdiff_t t = 0; t < cnt; ++t) s += a[t] * x[t * xstep]; return s; }
static inline TC ygbmv_tdot_c_s(const TC *restrict a, const TC *restrict x, ptrdiff_t cnt, ptrdiff_t xstep)
{ TC s = 0.0L + 0.0Li; for (ptrdiff_t t = 0; t < cnt; ++t) s += cconj(a[t]) * x[t * xstep]; return s; }
#endif


#define A_(i, j)  a[(size_t)(j) * lda + (i)]

#ifdef _OPENMP
static ptrdiff_t ygbmv_n_omp(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                       const TC *restrict a, ptrdiff_t lda,
                       const TC *restrict x, ptrdiff_t incx,
                       TC alpha, TC *restrict y, ptrdiff_t incy);
static ptrdiff_t ygbmv_t_omp(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                       const TC *restrict a, ptrdiff_t lda,
                       const TC *restrict x, ptrdiff_t incx,
                       TC alpha, TC *restrict y, ptrdiff_t incy, bool noconj);
#endif

static void ygbmv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    ptrdiff_t KL, ptrdiff_t KU,
    const TC *alpha_,
    const TC *restrict a, ptrdiff_t lda,
    const TC *restrict x, ptrdiff_t incx,
    const TC *beta_,
    TC *restrict y, ptrdiff_t incy)
{
    const TC alpha = *alpha_, beta = *beta_;
    const TC zero = 0.0L + 0.0Li, one = 1.0L + 0.0Li;
    const char TRANS = blas_up(trans);
    const bool noconj = (TRANS == 'T');

    if (m == 0 || n == 0 || (alpha == zero && beta == one)) return;

    const ptrdiff_t leny = (TRANS == 'N') ? m : n;
    const ptrdiff_t lenx = (TRANS == 'N') ? n : m;

    if (beta != one) {
        ptrdiff_t iy = (incy < 0) ? -(leny - 1) * incy : 0;
        if (beta == zero) for (ptrdiff_t i = 0; i < leny; ++i) { y[iy] = zero; iy += incy; }
        else              for (ptrdiff_t i = 0; i < leny; ++i) { y[iy] = beta * y[iy]; iy += incy; }
    }
    if (alpha == zero) return;

    const ptrdiff_t s1 = (ptrdiff_t)lda - 1;

    if (TRANS == 'N') {
#ifdef _OPENMP
        /* Cheap inline gate before the noinline call's marshalling, so the serial
         * gather below keeps its unperturbed register allocation (outlining tax). */
        if (m >= YGBMV_OMP_MIN && blas_omp_max_threads() > 1
            && ygbmv_n_omp(m, n, KL, KU, a, lda, x, incx, alpha, y, incy))
            return;
#endif
        /* Serial NoTrans row-gather: y[i] = alpha * Σ_j A(i,j)*x[j], accumulated in
         * a register-resident complex x87 scalar. A(i,j) = base[j*s1], an lda-1
         * anti-diagonal walk; j ranges over row i's band. No conjugation (A*x). */
        if (incx == 1 && incy == 1) {
            for (ptrdiff_t i = 0; i < m; ++i) {
                const ptrdiff_t j_lo = (i - KL > 0) ? (i - KL) : 0;
                const ptrdiff_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
                const TC *base = a + (KU + i);
                TC s = zero;
                for (ptrdiff_t j = j_lo; j < j_hi; ++j) s += base[(ptrdiff_t)j * s1] * x[j];
                y[i] += alpha * s;
            }
        } else {
            const ptrdiff_t ix0 = (incx < 0) ? -(ptrdiff_t)(lenx - 1) * incx : 0;
            const ptrdiff_t iy0 = (incy < 0) ? -(ptrdiff_t)(leny - 1) * incy : 0;
            for (ptrdiff_t i = 0; i < m; ++i) {
                const ptrdiff_t j_lo = (i - KL > 0) ? (i - KL) : 0;
                const ptrdiff_t j_hi = (i + KU + 1 < n) ? (i + KU + 1) : n;
                const TC *base = a + (KU + i);
                TC s = zero;
                ptrdiff_t xx = ix0 + (ptrdiff_t)j_lo * incx;
                for (ptrdiff_t j = j_lo; j < j_hi; ++j) { s += base[(ptrdiff_t)j * s1] * x[xx]; xx += incx; }
                y[iy0 + (ptrdiff_t)i * incy] += alpha * s;
            }
        }
    } else if (incx == 1 && incy == 1) {
        const bool use_omp = (n >= YGBMV_OMP_MIN && blas_omp_should_thread());
        /* Branch on use_omp in C source — `if(use_omp)` on the pragma still
         * outlines the loop body (egbmv Addendum 16), so duplicate it instead. */
#define YGBMV_T_BODY                                                          \
        for (ptrdiff_t j = 0; j < n; ++j) {                                         \
            TC s = zero;                                                       \
            const ptrdiff_t i_lo = (j - KU > 0) ? (j - KU) : 0;                     \
            const ptrdiff_t i_hi = (j + KL + 1 < m) ? (j + KL + 1) : m;             \
            const ptrdiff_t k = KU - j;                                            \
            if (noconj) s = ygbmv_tdot_n(&A_(k + i_lo, j), &x[i_lo], i_hi - i_lo);  \
            else        s = ygbmv_tdot_c(&A_(k + i_lo, j), &x[i_lo], i_hi - i_lo);  \
            y[j] += alpha * s;                                               \
        }
        if (use_omp) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            YGBMV_T_BODY
        } else {
            YGBMV_T_BODY
        }
#undef YGBMV_T_BODY
    } else {
#ifdef _OPENMP
        /* Thread the strided Trans/ConjTrans gather too (the contiguous Trans
         * path above already threads). Each y[j] is a disjoint complex dot over
         * column j, so it partitions over j with no race; strided x is gathered
         * to contiguous. noconj selects the T (no conj) vs C (conj) inner loop. */
        if (n >= YGBMV_OMP_MIN && blas_omp_max_threads() > 1
            && ygbmv_t_omp(m, n, KL, KU, a, lda, x, incx, alpha, y, incy, noconj))
            return;
#endif
        /* Strided Trans/ConjTrans gather (serial). noconj runs the strided 1-fxch
         * asm core directly over x (no gather pass -- the strided dot was only ~7%
         * off gfortran, so a gather-to-contiguous copy would cost more than it saves;
         * the asm's stack layout alone closes it). ConjTrans keeps the inline dot. */
        ptrdiff_t kx = (incx < 0) ? -(lenx - 1) * incx : 0;
        ptrdiff_t ky = (incy < 0) ? -(leny - 1) * incy : 0;
        ptrdiff_t jy = ky;
        for (ptrdiff_t j = 0; j < n; ++j) {
            TC s = zero;
            ptrdiff_t ix = kx;
            const ptrdiff_t i_lo = (j - KU > 0) ? (j - KU) : 0;
            const ptrdiff_t i_hi = (j + KL + 1 < m) ? (j + KL + 1) : m;
            const ptrdiff_t k = KU - j;
            if (noconj) s = ygbmv_tdot_n_s(&A_(k + i_lo, j), &x[ix], i_hi - i_lo, incx);
            else        s = ygbmv_tdot_c_s(&A_(k + i_lo, j), &x[ix], i_hi - i_lo, incx);
            y[jy] += alpha * s;
            jy += incy;
            if (j >= KU) kx += incx;
        }
    }
}

#ifdef _OPENMP
/* Row-partitioned NoTrans gather kernel: compute y[i] for i in [lo,hi) as a
 * register-resident complex band dot reading x and adding alpha*s into the
 * already-beta-scaled y[i*incy]. Same gather as the serial path (no conjugation).
 * Output rows partition across threads with no cross-thread write dependence --
 * no scratch, no zero-fill, no reduction, no barrier (x and y distinct). */
static void gbmv_n_rowgather(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                             ptrdiff_t lo, ptrdiff_t hi,
                             const TC *restrict a, ptrdiff_t lda,
                             const TC *restrict x, TC alpha,
                             TC *restrict y, ptrdiff_t incy)
{
    const ptrdiff_t s1 = lda - 1;
    for (ptrdiff_t i = lo; i < hi; ++i) {
        ptrdiff_t j_lo = (i - kl > 0) ? (i - kl) : 0;
        ptrdiff_t j_hi = (i + ku + 1 < n) ? (i + ku + 1) : n;
        const TC *base = a + (ku + i);
        TC s = 0.0L + 0.0Li;
        for (ptrdiff_t j = j_lo; j < j_hi; ++j) s += base[j * s1] * x[j];
        y[i * incy] += alpha * s;
    }
}

/* Threaded NoTrans complex general band matvec. Each thread owns a disjoint
 * output-row range [lo,hi): it gathers y[lo,hi) reading x. No cross-thread data
 * dependence (x and y distinct) -- no barrier, no scratch beyond the strided-x
 * gather buffer. Returns 1 if handled, 0 to fall back. Carved out (noinline) so
 * its bookkeeping does not pressure the serial gather's x87 allocation. */
__attribute__((noinline)) static ptrdiff_t ygbmv_n_omp(
    ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
    const TC *restrict a, ptrdiff_t lda,
    const TC *restrict x, ptrdiff_t incx,
    TC alpha, TC *restrict y, ptrdiff_t incy)
{
    if (m < YGBMV_OMP_MIN || !blas_omp_should_thread())
        return 0;
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads > YGBMV_MAX_CPUS) nthreads = YGBMV_MAX_CPUS;

    /* Negative-increment base adjustment so x[i*incx], y[i*incy] walk logically.
     * lenx = n (NoTrans reads N elements of x), leny = m (writes M of y). */
    if (incx < 0) x -= (ptrdiff_t)(n - 1) * incx;
    if (incy < 0) y -= (ptrdiff_t)(m - 1) * incy;

    /* Gather strided x to contiguous (logical order) so the inner dot is unit
     * stride; y is written disjointly per thread in place. */
    const TC *xptr = x;
    TC *xbuf = NULL;
    if (incx != 1) {
        xbuf = (TC *)blas_scratch_acquire((size_t)n * sizeof(TC));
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

/* Column-partitioned Trans/ConjTrans gather kernel: y[j] = alpha * Σ_i op(A(i,j))*x[i]
 * for j in [lo,hi), op = identity (noconj) or conjugate. Output columns partition
 * across threads with no cross-thread write dependence (x and y distinct). The
 * complex accumulator s stays register-resident; noconj/conj split as two loops so
 * the conj path isn't a per-element branch. */
static void gbmv_t_colgather(ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
                             ptrdiff_t lo, ptrdiff_t hi,
                             const TC *restrict a, ptrdiff_t lda,
                             const TC *restrict x, TC alpha,
                             TC *restrict y, ptrdiff_t incy, bool noconj)
{
    for (ptrdiff_t j = lo; j < hi; ++j) {
        const ptrdiff_t i_lo = (j - ku > 0) ? (j - ku) : 0;
        const ptrdiff_t i_hi = (j + kl + 1 < m) ? (j + kl + 1) : m;
        const ptrdiff_t k = ku - j;
        const TC *col = &A_(k + i_lo, j);
        TC s = 0.0L + 0.0Li;
        if (noconj) for (ptrdiff_t i = i_lo; i < i_hi; ++i) s += *col++ * x[i];
        else        for (ptrdiff_t i = i_lo; i < i_hi; ++i) s += cconj(*col++) * x[i];
        y[j * incy] += alpha * s;
    }
}

/* Threaded Trans/ConjTrans complex general band matvec (strided x and/or y). Each
 * thread owns a disjoint output-column range [lo,hi): it writes y[lo,hi) reading x.
 * No cross-thread dependence (x and y distinct) -- no barrier, no scratch beyond
 * the strided-x gather buffer. Returns 1 if handled, 0 to fall back. Trans reads
 * M elements of x and writes N of y. */
__attribute__((noinline)) static ptrdiff_t ygbmv_t_omp(
    ptrdiff_t m, ptrdiff_t n, ptrdiff_t kl, ptrdiff_t ku,
    const TC *restrict a, ptrdiff_t lda,
    const TC *restrict x, ptrdiff_t incx,
    TC alpha, TC *restrict y, ptrdiff_t incy, bool noconj)
{
    if (n < YGBMV_OMP_MIN || !blas_omp_should_thread())
        return 0;
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads > YGBMV_MAX_CPUS) nthreads = YGBMV_MAX_CPUS;

    if (incx < 0) x -= (ptrdiff_t)(m - 1) * incx;
    if (incy < 0) y -= (ptrdiff_t)(n - 1) * incy;

    const TC *xptr = x;
    TC *xbuf = NULL;
    if (incx != 1) {
        xbuf = (TC *)blas_scratch_acquire((size_t)m * sizeof(TC));
        for (ptrdiff_t i = 0; i < m; ++i) xbuf[i] = x[(ptrdiff_t)i * incx];
        xptr = xbuf;
    }

    #pragma omp parallel num_threads(nthreads)
    {
        ptrdiff_t tid = blas_omp_thread_num();
        ptrdiff_t lo = blas_part_bound(n, tid, blas_omp_num_threads());
        ptrdiff_t hi = blas_part_bound(n, tid + 1, blas_omp_num_threads());
        gbmv_t_colgather(m, n, kl, ku, lo, hi, a, lda, xptr, alpha, y, (ptrdiff_t)incy, noconj);
    }

    blas_scratch_release(xbuf);
    return 1;
}
#endif /* _OPENMP */

EPBLAS_FACADE_GBMV(ygbmv, TC)

#undef A_
