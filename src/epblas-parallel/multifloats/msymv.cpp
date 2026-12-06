/* msymv — multifloats real DD symmetric matrix-vector.
 * SIMD: per outer i, the inner k loop simultaneously updates y[k]
 * (axpy with temp1) and accumulates temp2 = sum A[k,i]*x[k]. The
 * same A[k,i] feeds both ops — single load, two uses. SoA-pack y
 * and x at entry, unpack y on exit. Horizontal-reduce 4-lane temp2
 * to scalar per i. */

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
#if defined(_OPENMP) && defined(MBLAS_SIMD_DD)
#include <cstring>
#include <omp.h>
#include "../common/blas_omp.h"
#include "mf_omp.h"
#define MSYMV_OMP_MIN 256
#define MSYMV_MAX_CPUS 256
#endif
#include "../common/epblas_facade.h"

namespace mf = multifloats;
using TR = mf::float64x2;


/* zero/one predicates — see mf_pred.h */
using mf_pred::eq0;
using mf_pred::eq1;

using mf_util::up;  /* char flag uppercase — mf_util.h */
namespace {
using mf_pred::zero_dd;   /* shared DD constants — mf_pred.h */

#ifdef MBLAS_SIMD_DD
using simd_exact::load_dd4;
/* Horizontal-reduce a 4-lane DD vector pair to scalar DD (lane 0
 * of result holds the sum across all 4 lanes). */
using simd_fast::hreduce;
#endif
}

#define A_(i, j)  a[static_cast<std::size_t>(j) * lda + (i)]

#ifdef MBLAS_SIMD_DD
/* AVX2+FMA under a possibly pre-Haswell baseline -march; this kernel is compiled
 * with the feature enabled and reached only behind mf_have_avx2_fma() at the call
 * sites below (msymv_omp and msymv_contig). Plain static (not always_inline) so it
 * is legally called from the baseline callers across the target mismatch. */
#pragma GCC push_options
#pragma GCC target("avx2,fma")
namespace {
/* One symmetric column i's contribution ADDED into the SoA accumulator
 * yacc_hi/yacc_lo: the temp1-axpy over the off-diagonal run, the diagonal, and
 * alpha*temp2 (temp2 = sum A[k,i]*x[k]) folded into yacc[i]. Every write is
 * additive (yacc += ...), so the same instructions serve both the serial path
 * (yacc = the shared beta-scaled y, columns applied in order → bit-identical to
 * the prior inline body) and the threaded path (yacc = a private zero buffer,
 * a disjoint column subset; partials reduced afterwards → within DD fuzz tol). */
static void
msymv_col_simd(bool lower, std::ptrdiff_t i, std::ptrdiff_t n, const TR *a, std::size_t lda,
          const TR *x, const double *x_hi, const double *x_lo,
          double *yacc_hi, double *yacc_lo, TR alpha)
{
    const TR temp1 = alpha * x[i];
    const __m256d t1h = _mm256_set1_pd(temp1.limbs[0]);
    const __m256d t1l = _mm256_set1_pd(temp1.limbs[1]);
    const TR *ai = &A_(0, i);
    const double *aip = reinterpret_cast<const double *>(ai);
    const __m256d zerov = _mm256_setzero_pd();
    __m256d s_h = zerov, s_l = zerov;
    if (lower) {
        /* Scalar diagonal first. */
        TR yi{yacc_hi[i], yacc_lo[i]};
        yi = yi + temp1 * ai[i];
        yacc_hi[i] = yi.limbs[0]; yacc_lo[i] = yi.limbs[1];
        std::ptrdiff_t k = i + 1;
        /* Align to 4-element boundary at start. */
        for (; k < n && (k & 3) != 0; ++k) {
            TR yk{yacc_hi[k], yacc_lo[k]};
            TR aki = ai[k];
            yk = yk + temp1 * aki;
            yacc_hi[k] = yk.limbs[0]; yacc_lo[k] = yk.limbs[1];
            TR xk{x_hi[k], x_lo[k]};
            TR t2 = aki * xk;
            double red_h[4], red_l[4];
            _mm256_storeu_pd(red_h, s_h); _mm256_storeu_pd(red_l, s_l);
            TR s{red_h[0], red_l[0]};
            s = s + t2;
            red_h[0] = s.limbs[0]; red_l[0] = s.limbs[1];
            s_h = _mm256_loadu_pd(red_h); s_l = _mm256_loadu_pd(red_l);
        }
        for (; k + 3 < n; k += 4) {
            __m256d a_h, a_l;
            load_dd4(aip + 2 * k, a_h, a_l);
            __m256d yh = _mm256_loadu_pd(yacc_hi + k);
            __m256d yl = _mm256_loadu_pd(yacc_lo + k);
            __m256d xh = _mm256_loadu_pd(x_hi + k);
            __m256d xl = _mm256_loadu_pd(x_lo + k);
            __m256d p1h, p1l;
            simd_fast::mul(t1h, t1l, a_h, a_l, p1h, p1l);
            __m256d nyh, nyl;
            simd_fast::add(yh, yl, p1h, p1l, nyh, nyl);
            _mm256_storeu_pd(yacc_hi + k, nyh);
            _mm256_storeu_pd(yacc_lo + k, nyl);
            __m256d p2h, p2l;
            simd_fast::mul(a_h, a_l, xh, xl, p2h, p2l);
            __m256d nsh, nsl;
            simd_fast::add(s_h, s_l, p2h, p2l, nsh, nsl);
            s_h = nsh; s_l = nsl;
        }
        TR temp2 = hreduce(s_h, s_l);
        for (; k < n; ++k) {
            TR yk{yacc_hi[k], yacc_lo[k]};
            TR aki = ai[k];
            yk = yk + temp1 * aki;
            yacc_hi[k] = yk.limbs[0]; yacc_lo[k] = yk.limbs[1];
            temp2 = temp2 + aki * TR{x_hi[k], x_lo[k]};
        }
        TR yi2{yacc_hi[i], yacc_lo[i]};
        yi2 = yi2 + alpha * temp2;
        yacc_hi[i] = yi2.limbs[0]; yacc_lo[i] = yi2.limbs[1];
    } else {  /* UPLO == 'U', inner k = 0..i-1 (already 4-aligned at k=0) */
        std::ptrdiff_t k = 0;
        for (; k + 3 < i; k += 4) {
            __m256d a_h, a_l;
            load_dd4(aip + 2 * k, a_h, a_l);
            __m256d yh = _mm256_loadu_pd(yacc_hi + k);
            __m256d yl = _mm256_loadu_pd(yacc_lo + k);
            __m256d xh = _mm256_loadu_pd(x_hi + k);
            __m256d xl = _mm256_loadu_pd(x_lo + k);
            __m256d p1h, p1l;
            simd_fast::mul(t1h, t1l, a_h, a_l, p1h, p1l);
            __m256d nyh, nyl;
            simd_fast::add(yh, yl, p1h, p1l, nyh, nyl);
            _mm256_storeu_pd(yacc_hi + k, nyh);
            _mm256_storeu_pd(yacc_lo + k, nyl);
            __m256d p2h, p2l;
            simd_fast::mul(a_h, a_l, xh, xl, p2h, p2l);
            __m256d nsh, nsl;
            simd_fast::add(s_h, s_l, p2h, p2l, nsh, nsl);
            s_h = nsh; s_l = nsl;
        }
        TR temp2 = hreduce(s_h, s_l);
        for (; k < i; ++k) {
            TR yk{yacc_hi[k], yacc_lo[k]};
            TR aki = ai[k];
            yk = yk + temp1 * aki;
            yacc_hi[k] = yk.limbs[0]; yacc_lo[k] = yk.limbs[1];
            temp2 = temp2 + aki * TR{x_hi[k], x_lo[k]};
        }
        TR yi{yacc_hi[i], yacc_lo[i]};
        yi = yi + temp1 * ai[i] + alpha * temp2;
        yacc_hi[i] = yi.limbs[0]; yacc_lo[i] = yi.limbs[1];
    }
}
}
#pragma GCC pop_options
#endif

#if defined(_OPENMP) && defined(MBLAS_SIMD_DD)
/* Threaded symmetric matvec. y_hi/y_lo enter holding the beta-scaled y. Columns
 * are split into area-balanced CONTIGUOUS slices (per-column work ~ (N-i) lower /
 * ~i upper -> tri_area_bounds, heavy_high=upper), each thread folding its slice
 * into a private zero buffer via msymv_col (contiguous A + localized row writes).
 * A BOUNDED reduction then sums just each thread's populated row window (lower:
 * col i writes rows [i,N) -> thread window [range[t],N); upper: rows [0,i] ->
 * [0,range[t+1])) onto y. Escapes the old cyclic scheme's O(nthreads*N) full
 * fold. Reorders the per-row sum vs serial -> within DD fuzz tol. Returns true
 * if handled. */
__attribute__((noinline)) static bool msymv_omp(
    bool lower, std::ptrdiff_t n, const TR *a, std::size_t lda, const TR *x,
    const double *x_hi, const double *x_lo,
    double *y_hi, double *y_lo, TR alpha)
{
    std::ptrdiff_t nthreads = blas_omp_max_threads();
    if (!blas_omp_should_thread()) return false;
    if (nthreads > MSYMV_MAX_CPUS) nthreads = MSYMV_MAX_CPUS;

    std::ptrdiff_t range[MSYMV_MAX_CPUS + 1];
    std::ptrdiff_t ncpu = mf_omp::tri_area_bounds(n, nthreads, 3, 4, !lower,
                                       MSYMV_MAX_CPUS, range);
    if (ncpu <= 1) return false;

    const std::size_t N_pad = (static_cast<std::size_t>(n) + 3) & ~static_cast<std::size_t>(3);
    const std::size_t per = 2 * N_pad;
    double *pool = static_cast<double *>(
        blas_scratch_acquire(static_cast<std::size_t>(ncpu) * per * sizeof(double)));
    std::memset(pool, 0, static_cast<std::size_t>(ncpu) * per * sizeof(double));

    #pragma omp parallel for schedule(static, 1) num_threads(ncpu)
    for (std::ptrdiff_t tid = 0; tid < ncpu; ++tid)
    {
        double *yp_hi = pool + static_cast<std::size_t>(tid) * per;
        double *yp_lo = yp_hi + N_pad;
        for (std::ptrdiff_t i = (std::ptrdiff_t)range[tid]; i < (std::ptrdiff_t)range[tid + 1]; ++i)
            msymv_col_simd(lower, i, n, a, lda, x, x_hi, x_lo, yp_hi, yp_lo, alpha);
    }

    /* Bounded reduction: fold each thread's populated row window onto y. */
    for (std::ptrdiff_t t = 0; t < ncpu; ++t) {
        const double *yp_hi = pool + static_cast<std::size_t>(t) * per;
        const double *yp_lo = yp_hi + N_pad;
        std::ptrdiff_t k_from, k_to;
        mf_omp::tri_row_window(t, !lower, range, n, k_from, k_to);
        for (std::ptrdiff_t k = k_from; k < k_to; ++k) {
            TR yk{y_hi[k], y_lo[k]};
            yk = yk + TR{yp_hi[k], yp_lo[k]};
            y_hi[k] = yk.limbs[0]; y_lo[k] = yk.limbs[1];
        }
    }
    blas_scratch_release(pool);
    return true;
}
#endif

/* Contiguous (unit-stride) symmetric matvec core: y += alpha*A*x, y pre-beta'd.
 * SIMD build packs x/y to SoA and runs the threaded/serial msymv_col; the scalar
 * fallback build runs the reference column loops. Strided callers gather x/y to
 * contiguous scratch and scatter y back, so this single core serves every case. */
static void msymv_contig(bool lower, std::ptrdiff_t n, const TR *a, std::size_t lda,
                         const TR *x, TR *y, TR alpha)
{
#ifdef MBLAS_SIMD_DD
    if (mf_have_avx2_fma()) {
    const std::size_t N_pad = (static_cast<std::size_t>(n) + 3) & ~static_cast<std::size_t>(3);
    double *x_hi = static_cast<double *>(blas_scratch_acquire(N_pad * sizeof(double)));
    double *x_lo = static_cast<double *>(blas_scratch_acquire(N_pad * sizeof(double)));
    double *y_hi = static_cast<double *>(blas_scratch_acquire(N_pad * sizeof(double)));
    double *y_lo = static_cast<double *>(blas_scratch_acquire(N_pad * sizeof(double)));
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        x_hi[i] = x[i].limbs[0]; x_lo[i] = x[i].limbs[1];
        y_hi[i] = y[i].limbs[0]; y_lo[i] = y[i].limbs[1];
    }
    for (std::size_t i = static_cast<std::size_t>(n); i < N_pad; ++i) {
        x_hi[i] = 0.0; x_lo[i] = 0.0; y_hi[i] = 0.0; y_lo[i] = 0.0;
    }
    bool done_omp = false;
#if defined(_OPENMP)
    if (n >= MSYMV_OMP_MIN && blas_omp_available())
        done_omp = msymv_omp(lower, n, a, lda, x, x_hi, x_lo, y_hi, y_lo, alpha);
#endif
    if (!done_omp)
        for (std::ptrdiff_t i = 0; i < n; ++i)
            msymv_col_simd(lower, i, n, a, lda, x, x_hi, x_lo, y_hi, y_lo, alpha);
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        y[i].limbs[0] = y_hi[i]; y[i].limbs[1] = y_lo[i];
    }
    blas_scratch_release(x_hi); blas_scratch_release(x_lo); blas_scratch_release(y_hi); blas_scratch_release(y_lo);
    return;
    }
#endif
    if (lower) {
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            const TR temp1 = alpha * x[i];
            TR temp2 = zero_dd;
            const TR *ai = &A_(0, i);
            y[i] = y[i] + temp1 * ai[i];
            for (std::ptrdiff_t k = i + 1; k < n; ++k) {
                y[k]  = y[k] + temp1 * ai[k];
                temp2 = temp2 + ai[k] * x[k];
            }
            y[i] = y[i] + alpha * temp2;
        }
    } else {
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            const TR temp1 = alpha * x[i];
            TR temp2 = zero_dd;
            const TR *ai = &A_(0, i);
            for (std::ptrdiff_t k = 0; k < i; ++k) {
                y[k]  = y[k] + temp1 * ai[k];
                temp2 = temp2 + ai[k] * x[k];
            }
            y[i] = y[i] + temp1 * ai[i] + alpha * temp2;
        }
    }
}

static void msymv_core(
    char uplo,
    std::ptrdiff_t n,
    const TR *alpha_,
    const TR *a, std::ptrdiff_t lda_,
    const TR *x, std::ptrdiff_t incx,
    const TR *beta_,
    TR *y, std::ptrdiff_t incy)
{
    const std::size_t lda = static_cast<std::size_t>(lda_);
    const TR alpha = *alpha_, beta = *beta_;
    const bool lower = (up(&uplo) == 'L');

    if (n == 0) return;

    mf_kernels::scale_y(n, beta, y, incy);
    if (eq0(alpha)) return;

    if (incx == 1 && incy == 1) {
        msymv_contig(lower, n, a, lda, x, y, alpha);
        return;
    }

    /* Strided x,y: gather to unit stride (y already beta-applied), run the SIMD
     * core, scatter y back. Handles negative increments; O(N) gather vs O(N^2). */
    std::vector<TR> xs(static_cast<std::size_t>(n)), ys(static_cast<std::size_t>(n));
    mf_kernels::gather_strided(n, x, incx, xs.data());
    mf_kernels::gather_strided(n, y, incy, ys.data());
    msymv_contig(lower, n, a, lda, xs.data(), ys.data(), alpha);
    mf_kernels::scatter_strided(n, y, incy, ys.data());
}

extern "C" {
EPBLAS_FACADE_SYMV(msymv, TR)
}

#undef A_
