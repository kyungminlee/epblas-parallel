/*
 * mgemv — multifloats real DD general matrix-vector multiply.
 *
 * Both NoTrans and Trans run an AVX2 SoA-DD core on contiguous data:
 *   - NoTrans packs y to SoA scratch and threads over disjoint output-row
 *     bands, each band running the column scatter (SIMD mul + add).
 *   - Trans packs x to SoA scratch and threads over columns, each an
 *     independent SIMD dot reduced (hi/lo horizontal) into y[j].
 * Strided x/y are gathered to unit stride, run through the same cores, and
 * scattered back (O(M+N) gather vs O(M*N) work), so the SIMD+threaded path
 * serves every increment combination.
 */

#include <cstddef>
#include <cstdlib>
#include <cctype>
#include <vector>
#include <multifloats.h>
#include "mf_util.h"
#include "mf_pred.h"
#include "mf_kernels.h"
#ifdef MBLAS_SIMD_DD
#include "mf_simd_fast.h"
#include "mf_simd_exact.h"
#include <immintrin.h>
#endif
#include "mf_dispatch.h"   /* mf_have_avx2_fma() runtime gate */
#include "../common/blas_alloc.h"
#ifdef _OPENMP
#include <omp.h>
#include "../common/blas_omp.h"
#endif
#include "../common/epblas_facade.h"

namespace mf = multifloats;
using TR = mf::float64x2;


/* zero/one predicates — see mf_pred.h */
using mf_pred::eq0;
using mf_pred::eq1;

using mf_util::up;  /* char flag uppercase — mf_util.h */
namespace {

#define MGEMV_OMP_MIN 64
#ifdef _OPENMP
#define MGEMV_MAX_CPUS 256
#endif


using mf_pred::zero_dd;   /* shared DD constants — mf_pred.h */

#ifdef MBLAS_SIMD_DD
using simd_exact::load_dd4;
#endif

} /* namespace */

#define A_(i, j)  a[static_cast<std::size_t>(j) * lda + (i)]

/* Contiguous NoTrans core: y += alpha*A*x, x len N, y len M (pre-beta'd).
 * Threaded over disjoint output-row bands [lo,hi) — each thread runs the column
 * scatter over only its rows (matrix read contiguous in i; ascending j ->
 * bit-exact vs serial). SIMD build packs y to SoA and uses the AVX2 DD kernel;
 * the scalar fallback runs the reference inner loop. */
#ifdef MBLAS_SIMD_DD
/* AVX2+FMA NoTrans core, compiled under target("avx2,fma") so it builds even when
 * the library's baseline -march is pre-Haswell; reached only behind the
 * mf_have_avx2_fma() runtime probe in mgemv_n_contig below. */
#pragma GCC push_options
#pragma GCC target("avx2,fma")
static void mgemv_n_contig_simd(std::ptrdiff_t m, std::ptrdiff_t n, TR alpha, const TR *a, std::size_t lda,
                                const TR *x, TR *y, std::ptrdiff_t nthreads)
{
    const std::size_t M_pad = (static_cast<std::size_t>(m) + 3) & ~static_cast<std::size_t>(3);
    double *y_hi = static_cast<double *>(blas_scratch_acquire(M_pad * sizeof(double)));
    double *y_lo = static_cast<double *>(blas_scratch_acquire(M_pad * sizeof(double)));
    for (std::ptrdiff_t i = 0; i < m; ++i) { y_hi[i] = y[i].limbs[0]; y_lo[i] = y[i].limbs[1]; }
    for (std::size_t i = static_cast<std::size_t>(m); i < M_pad; ++i) { y_hi[i] = 0.0; y_lo[i] = 0.0; }
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthreads)
#endif
    {
        std::ptrdiff_t tid = 0, nth = nthreads;
#ifdef _OPENMP
        tid = blas_omp_thread_num();
        nth = blas_omp_num_threads();
#endif
        const std::ptrdiff_t lo = blas_part_bound(m, tid, nth);
        const std::ptrdiff_t hi = blas_part_bound(m, tid + 1, nth);
        for (std::ptrdiff_t j = 0; j < n; ++j) {
            const TR xj = x[j];
            if (eq0(xj)) continue;
            const TR t = alpha * xj;
            const __m256d thi = _mm256_set1_pd(t.limbs[0]);
            const __m256d tlo = _mm256_set1_pd(t.limbs[1]);
            const double *aj = reinterpret_cast<const double *>(&A_(0, j));
            const TR *ajs = &A_(0, j);
            std::ptrdiff_t i = lo;
            for (; i + 3 < hi; i += 4) {
                __m256d a_hi, a_lo;
                load_dd4(aj + 2 * i, a_hi, a_lo);
                __m256d p_hi, p_lo;
                simd_fast::mul(thi, tlo, a_hi, a_lo, p_hi, p_lo);
                __m256d yh = _mm256_loadu_pd(y_hi + i);
                __m256d yl = _mm256_loadu_pd(y_lo + i);
                __m256d nyh, nyl;
                simd_fast::add(yh, yl, p_hi, p_lo, nyh, nyl);
                _mm256_storeu_pd(y_hi + i, nyh);
                _mm256_storeu_pd(y_lo + i, nyl);
            }
            for (; i < hi; ++i) {
                TR yi = TR{y_hi[i], y_lo[i]} + t * ajs[i];
                y_hi[i] = yi.limbs[0]; y_lo[i] = yi.limbs[1];
            }
        }
    }
    for (std::ptrdiff_t i = 0; i < m; ++i) { y[i].limbs[0] = y_hi[i]; y[i].limbs[1] = y_lo[i]; }
    blas_scratch_release(y_hi); blas_scratch_release(y_lo);
}
#pragma GCC pop_options
#endif  /* MBLAS_SIMD_DD */

static void mgemv_n_contig(std::ptrdiff_t m, std::ptrdiff_t n, TR alpha, const TR *a, std::size_t lda,
                           const TR *x, TR *y)
{
    std::ptrdiff_t nthreads = 1;
#ifdef _OPENMP
    if (m >= MGEMV_OMP_MIN && blas_omp_should_thread()) {
        nthreads = blas_omp_max_threads();
        if (nthreads > MGEMV_MAX_CPUS) nthreads = MGEMV_MAX_CPUS;
    }
#endif
#ifdef MBLAS_SIMD_DD
    if (mf_have_avx2_fma()) { mgemv_n_contig_simd(m, n, alpha, a, lda, x, y, nthreads); return; }
#endif
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthreads)
#endif
    {
        std::ptrdiff_t tid = 0, nth = nthreads;
#ifdef _OPENMP
        tid = blas_omp_thread_num();
        nth = blas_omp_num_threads();
#endif
        const std::ptrdiff_t lo = blas_part_bound(m, tid, nth);
        const std::ptrdiff_t hi = blas_part_bound(m, tid + 1, nth);
        for (std::ptrdiff_t j = 0; j < n; ++j) {
            const TR xj = x[j];
            if (eq0(xj)) continue;
            const TR t = alpha * xj;
            const TR *aj = &A_(0, j);
            for (std::ptrdiff_t i = lo; i < hi; ++i) y[i] = y[i] + t * aj[i];
        }
    }
}

/* Contiguous Trans core: y += alpha*A^T*x, x len M, y len N (pre-beta'd).
 * Columns are independent dots over the shared read-only x; thread over j
 * (disjoint y[j], per-j reduction order fixed). SIMD build runs a 4-lane SoA
 * DD accumulator + hi/lo horizontal reduce; scalar fallback a plain dot. */
#ifdef MBLAS_SIMD_DD
/* AVX2+FMA Trans core, compiled under target("avx2,fma"); reached only behind the
 * mf_have_avx2_fma() runtime probe in mgemv_t_contig below. */
#pragma GCC push_options
#pragma GCC target("avx2,fma")
static void mgemv_t_contig_simd(std::ptrdiff_t m, std::ptrdiff_t n, TR alpha, const TR *a, std::size_t lda,
                                const TR *x, TR *y)
{
#ifdef _OPENMP
    const bool use_omp = (n >= MGEMV_OMP_MIN && blas_omp_should_thread());
#endif
    const std::size_t M_pad = (static_cast<std::size_t>(m) + 3) & ~static_cast<std::size_t>(3);
    double *x_hi = static_cast<double *>(blas_scratch_acquire(M_pad * sizeof(double)));
    double *x_lo = static_cast<double *>(blas_scratch_acquire(M_pad * sizeof(double)));
    for (std::ptrdiff_t i = 0; i < m; ++i) { x_hi[i] = x[i].limbs[0]; x_lo[i] = x[i].limbs[1]; }
    for (std::size_t i = static_cast<std::size_t>(m); i < M_pad; ++i) { x_hi[i] = 0.0; x_lo[i] = 0.0; }
    const __m256d zerov = _mm256_setzero_pd();
#ifdef _OPENMP
    #pragma omp parallel for if(use_omp) schedule(static)
#endif
    for (std::ptrdiff_t j = 0; j < n; ++j) {
        const double *aj = reinterpret_cast<const double *>(&A_(0, j));
        __m256d s_h = zerov, s_l = zerov;
        std::ptrdiff_t i = 0;
        for (; i + 3 < m; i += 4) {
            __m256d a_h, a_l;
            load_dd4(aj + 2 * i, a_h, a_l);
            __m256d xh = _mm256_loadu_pd(x_hi + i);
            __m256d xl = _mm256_loadu_pd(x_lo + i);
            __m256d p_h, p_l;
            simd_fast::mul(a_h, a_l, xh, xl, p_h, p_l);
            __m256d nh, nl;
            simd_fast::add(s_h, s_l, p_h, p_l, nh, nl);
            s_h = nh; s_l = nl;
        }
        /* Horizontal-reduce the 4-lane DD accumulator to scalar DD. */
        __m256d sh_sw = _mm256_permute2f128_pd(s_h, s_h, 0x01);
        __m256d sl_sw = _mm256_permute2f128_pd(s_l, s_l, 0x01);
        __m256d p_h, p_l;
        simd_fast::add(s_h, s_l, sh_sw, sl_sw, p_h, p_l);
        __m256d ph_sw = _mm256_shuffle_pd(p_h, p_h, 0x5);
        __m256d pl_sw = _mm256_shuffle_pd(p_l, p_l, 0x5);
        __m256d r_h, r_l;
        simd_fast::add(p_h, p_l, ph_sw, pl_sw, r_h, r_l);
        double red_h[4], red_l[4];
        _mm256_storeu_pd(red_h, r_h);
        _mm256_storeu_pd(red_l, r_l);
        TR s{red_h[0], red_l[0]};
        const TR *ajs = &A_(0, j);
        for (; i < m; ++i) s = s + ajs[i] * TR{x_hi[i], x_lo[i]};
        y[j] = y[j] + alpha * s;
    }
    blas_scratch_release(x_hi); blas_scratch_release(x_lo);
}
#pragma GCC pop_options
#endif  /* MBLAS_SIMD_DD */

static void mgemv_t_contig(std::ptrdiff_t m, std::ptrdiff_t n, TR alpha, const TR *a, std::size_t lda,
                           const TR *x, TR *y)
{
#ifdef MBLAS_SIMD_DD
    if (mf_have_avx2_fma()) { mgemv_t_contig_simd(m, n, alpha, a, lda, x, y); return; }
#endif
#ifdef _OPENMP
    const bool use_omp = (n >= MGEMV_OMP_MIN && blas_omp_should_thread());
    #pragma omp parallel for if(use_omp) schedule(static)
#endif
    for (std::ptrdiff_t j = 0; j < n; ++j) {
        const TR *aj = &A_(0, j);
        TR s = zero_dd;
        for (std::ptrdiff_t i = 0; i < m; ++i) s = s + aj[i] * x[i];
        y[j] = y[j] + alpha * s;
    }
}

static void mgemv_core(
    char trans,
    std::ptrdiff_t m, std::ptrdiff_t n,
    const TR *alpha_,
    const TR *a, std::ptrdiff_t lda_,
    const TR *x, std::ptrdiff_t incx,
    const TR *beta_,
    TR *y, std::ptrdiff_t incy)
{
    const std::size_t lda = static_cast<std::size_t>(lda_);
    const TR alpha = *alpha_, beta = *beta_;
    char TRANS = up(&trans);
    if (TRANS == 'C') TRANS = 'T';
    const bool notrans = (TRANS == 'N');

    if (m == 0 || n == 0) return;

    const std::ptrdiff_t leny = notrans ? m : n;
    const std::ptrdiff_t lenx = notrans ? n : m;

    mf_kernels::scale_y(leny, beta, y, incy);
    if (eq0(alpha)) return;

    if (incx == 1 && incy == 1) {
        if (notrans) mgemv_n_contig(m, n, alpha, a, lda, x, y);
        else         mgemv_t_contig(m, n, alpha, a, lda, x, y);
        return;
    }

    /* Strided x,y: gather to unit stride (y already beta-applied), run the SIMD
     * core, scatter y back. Handles negative increments; O(M+N) gather. */
    std::vector<TR> xs(static_cast<std::size_t>(lenx)), ys(static_cast<std::size_t>(leny));
    mf_kernels::gather_strided(lenx, x, incx, xs.data());
    mf_kernels::gather_strided(leny, y, incy, ys.data());
    if (notrans) mgemv_n_contig(m, n, alpha, a, lda, xs.data(), ys.data());
    else         mgemv_t_contig(m, n, alpha, a, lda, xs.data(), ys.data());
    mf_kernels::scatter_strided(leny, y, incy, ys.data());
}

extern "C" {
EPBLAS_FACADE_GEMV(mgemv, TR)
}

#undef A_
