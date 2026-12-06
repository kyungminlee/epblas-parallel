/*
 * xtrmv — kind16 complex triangular matrix-vector.
 *   x := A·x (TRANS='N'), Aᵀ·x (TRANS='T'), or Aᴴ·x (TRANS='C')
 *
 * Serial reference is the in-place Netlib column sweep (sequential). The
 * threaded path (incx==1, large N) dissolves the in-place dependency with an
 * external output buffer, mirroring kind10 ytrmv (Addendum 36):
 *   - TRANS='N': column j scatters into x[i] (overlapping across threads) ->
 *     per-thread y_priv + reduce.
 *   - TRANS='T'/'C': y[j] = dot(op(column j), x), disjoint per thread -> shared
 *     buffer, no reduce, copy back. ConjTrans conjugates band + diagonal.
 * Quad complex arithmetic is heavy under libquadmath, so per-column work
 * amortizes the fork/buffer almost immediately. Serial reference byte-for-byte. */

#include <stddef.h>
#include <stdbool.h>
#include "../common/blas_char.h"
#include <ctype.h>
#include <quadmath.h>
#ifdef _OPENMP
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include "../common/blas_omp.h"
#endif
#include "../common/blas_alloc.h"
#include "../common/epblas_facade.h"

typedef __complex128 TC;



static inline TC cconj(TC z) { return conjq(z); }
#define A_(i, j)  a[(size_t)(j) * lda + (i)]

#ifndef XTRMV_OMP_MIN
#define XTRMV_OMP_MIN 128
#endif

/* See qtrmv.c: Upper NoTrans at large N switches from cyclic schedule(static,1)
 * to a contiguous sqrt-balanced block partition so each thread streams one
 * sequential column slab instead of cyclically scattered columns. */
#ifndef XTRMV_BLOCK_MIN
#define XTRMV_BLOCK_MIN 320
#endif

#ifdef _OPENMP
/* Contiguous triangular block partition for Upper NoTrans — mirror of
 * qtrmv_blkrange (port of the openblas trmv_thread sqrt-partition). Work per
 * column j is proportional to j, so the narrow slab lands at the heavy high
 * columns. range[0..nthreads] are column boundaries over [0,n). */
static void xtrmv_blkrange(ptrdiff_t n, ptrdiff_t nthreads, ptrdiff_t *range)
{
    const ptrdiff_t mask = 7;
    const double dnum = (double)n * (double)n / (double)nthreads;
    range[nthreads] = n;
    ptrdiff_t i = 0;
    ptrdiff_t nc = 0;
    while (i < n && nc < nthreads) {
        ptrdiff_t width;
        if (nthreads - nc > 1) {
            const double di = (double)(n - i);
            if (di * di - dnum > 0.0)
                width = ((ptrdiff_t)(-sqrt(di * di - dnum) + di) + mask) & ~mask;
            else
                width = n - i;
            if (width < 16) width = 16;
            if (width > n - i) width = n - i;
        } else {
            width = n - i;
        }
        range[nthreads - nc - 1] = range[nthreads - nc] - width;
        nc++;
        i += width;
    }
    for (ptrdiff_t t = 0; t < nthreads - nc; ++t) range[t] = range[nthreads - nc];
}

/* Threaded out-of-place path (incx==1). Returns 1 if handled, 0 to fall back to
 * the serial reference. noinline so the serial loops compile in a clean register
 * context. trans_t = (TRANS != 'N'), conj_a = (TRANS == 'C'). */
__attribute__((noinline))
static bool xtrmv_omp(bool upper, bool trans_t, bool conj_a, bool nounit, ptrdiff_t n, ptrdiff_t lda,
                     const TC *restrict a, TC *restrict x)
{
    const ptrdiff_t nthreads = blas_omp_max_threads();
    if (n < XTRMV_OMP_MIN || !blas_omp_should_thread()) return 0;
    const TC zero = 0.0Q + 0.0Qi;
    const TC one  = 1.0Q + 0.0Qi;

    if (!trans_t) {
        /* TRANS='N': per-thread y_priv + reduction (cross-thread overlapping writes).
         * Upper at large N uses a contiguous sqrt-balanced column-slab partition
         * (xtrmv_blkrange); Lower and small N keep cyclic schedule(static,1). */
        TC *y_priv_all = (TC *)blas_scratch_acquire_zeroed((size_t)nthreads * (size_t)n, sizeof(TC));
        ptrdiff_t *rng = NULL;
        if (upper && n >= XTRMV_BLOCK_MIN) {
            rng = (ptrdiff_t *)blas_scratch_acquire(((size_t)nthreads + 1) * sizeof(ptrdiff_t));
            xtrmv_blkrange(n, nthreads, rng);
        }
        const bool blk = (rng != NULL);
        #pragma omp parallel num_threads(nthreads)
        {
            const ptrdiff_t tid = blas_omp_thread_num();
            TC *y_priv = &y_priv_all[(size_t)tid * n];  /* zero-initialized */
            if (!upper) {
                #pragma omp for schedule(static, 1)
                for (ptrdiff_t j = 0; j < n; ++j) {
                    const TC xj = x[j];
                    const TC *aj = &A_(0, j);
                    y_priv[j] += xj * (nounit ? aj[j] : one);
                    for (ptrdiff_t i = j + 1; i < n; ++i) y_priv[i] += xj * aj[i];
                }
            } else if (blk) {
                /* Workshare over the block index: rng[] is sized for the
                 * requested team, so a short team still covers every block.
                 * A full team gets block b on thread b. */
                #pragma omp for schedule(static, 1)
                for (ptrdiff_t b = 0; b < nthreads; ++b) {
                    for (ptrdiff_t j = rng[b]; j < rng[b + 1]; ++j) {
                        const TC xj = x[j];
                        const TC *aj = &A_(0, j);
                        for (ptrdiff_t i = 0; i < j; ++i) y_priv[i] += xj * aj[i];
                        y_priv[j] += xj * (nounit ? aj[j] : one);
                    }
                }
            } else {
                #pragma omp for schedule(static, 1)
                for (ptrdiff_t j = 0; j < n; ++j) {
                    const TC xj = x[j];
                    const TC *aj = &A_(0, j);
                    for (ptrdiff_t i = 0; i < j; ++i) y_priv[i] += xj * aj[i];
                    y_priv[j] += xj * (nounit ? aj[j] : one);
                }
            }
            /* Every arm ends in an omp-for's implicit barrier; this explicit one
             * is redundant and only marks that the reduce needs all y_priv done. */
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                TC s = zero;
                for (ptrdiff_t t = 0; t < nthreads; ++t) s += y_priv_all[(size_t)t * n + i];
                x[i] = s;
            }
        }
        blas_scratch_release(rng);
        blas_scratch_release(y_priv_all);
        return 1;
    } else {
        /* TRANS='T'/'C': each j writes its own output slot. */
        TC *y_buf = (TC *)blas_scratch_acquire((size_t)n * sizeof(TC));
        #pragma omp parallel num_threads(nthreads)
        {
            if (!upper) {
                #pragma omp for schedule(static, 1)
                for (ptrdiff_t j = 0; j < n; ++j) {
                    TC temp = x[j];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    const TC *aj = &A_(0, j);
                    if (conj_a) for (ptrdiff_t i = j + 1; i < n; ++i) temp += cconj(aj[i]) * x[i];
                    else        for (ptrdiff_t i = j + 1; i < n; ++i) temp += aj[i] * x[i];
                    y_buf[j] = temp;
                }
            } else {
                #pragma omp for schedule(static, 1)
                for (ptrdiff_t j = 0; j < n; ++j) {
                    /* Descending accumulation, matching the serial arm and
                     * netlib ZTRMV (keeps OMP bit-consistent). */
                    TC temp = x[j];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    const TC *aj = &A_(0, j);
                    if (conj_a) for (ptrdiff_t i = j - 1; i >= 0; --i) temp += cconj(aj[i]) * x[i];
                    else        for (ptrdiff_t i = j - 1; i >= 0; --i) temp += aj[i] * x[i];
                    y_buf[j] = temp;
                }
            }
            #pragma omp for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) x[i] = y_buf[i];
        }
        blas_scratch_release(y_buf);
        return 1;
    }
}
#endif /* _OPENMP */

void xtrmv_core(
    char uplo, char trans, char diag,
    ptrdiff_t n,
    const TC *restrict a, ptrdiff_t lda,
    TC *restrict x, ptrdiff_t incx)
{
    const char UPLO = blas_up(uplo);
    const char TRANS   = blas_up(trans);
    const char DIAG = blas_up(diag);
    const bool nounit = (DIAG != 'U');

    if (n == 0) return;
    const TC zero = 0.0Q + 0.0Qi;

    if (incx == 1) {
#ifdef _OPENMP
        if (xtrmv_omp(UPLO == 'U', TRANS != 'N', TRANS == 'C', nounit, n, lda, a, x)) return;
#endif
        if (TRANS == 'N') {
            if (UPLO == 'L') {
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    const TC temp = x[j];
                    if (temp != zero) {
                        const TC *aj = &A_(0, j);
                        for (ptrdiff_t i = j + 1; i < n; ++i) x[i] += temp * aj[i];
                    }
                    if (nounit) x[j] *= A_(j, j);
                }
            } else {
                for (ptrdiff_t j = 0; j < n; ++j) {
                    const TC temp = x[j];
                    if (temp != zero) {
                        const TC *aj = &A_(0, j);
                        for (ptrdiff_t i = 0; i < j; ++i) x[i] += temp * aj[i];
                    }
                    if (nounit) x[j] *= A_(j, j);
                }
            }
        } else {
            const bool conj_a = (TRANS == 'C');
            if (UPLO == 'L') {
                for (ptrdiff_t j = 0; j < n; ++j) {
                    TC temp = x[j];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    const TC *aj = &A_(0, j);
                    if (conj_a) {
                        for (ptrdiff_t i = j + 1; i < n; ++i) temp += cconj(aj[i]) * x[i];
                    } else {
                        for (ptrdiff_t i = j + 1; i < n; ++i) temp += aj[i] * x[i];
                    }
                    x[j] = temp;
                }
            } else {
                /* Descending dot = netlib ZTRMV's order: fewer soft-float
                 * branch misses (same mechanism as qtrsv) and bit-exact
                 * vs netlib. */
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    TC temp = x[j];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    const TC *aj = &A_(0, j);
                    if (conj_a) {
                        for (ptrdiff_t i = j - 1; i >= 0; --i) temp += cconj(aj[i]) * x[i];
                    } else {
                        for (ptrdiff_t i = j - 1; i >= 0; --i) temp += aj[i] * x[i];
                    }
                    x[j] = temp;
                }
            }
        }
    } else {
        ptrdiff_t kx = (incx < 0) ? -(n - 1) * incx : 0;
#ifdef _OPENMP
        /* Thread the strided path by gathering x into a contiguous buffer,
         * driving the shared OMP core, and scattering back — the threading
         * lives in one place (xtrmv_omp) and the serial strided code below
         * stays byte-for-byte unchanged. */
        if (n >= XTRMV_OMP_MIN && blas_omp_should_thread()) {
            TC *xc = (TC *)blas_scratch_acquire((size_t)n * sizeof(TC));
            for (ptrdiff_t i = 0; i < n; ++i) xc[i] = x[kx + i * incx];
            if (xtrmv_omp(UPLO == 'U', TRANS != 'N', TRANS == 'C', nounit, n, lda, a, xc)) {
                for (ptrdiff_t i = 0; i < n; ++i) x[kx + i * incx] = xc[i];
                blas_scratch_release(xc);
                return;
            }
            blas_scratch_release(xc);
        }
#endif
        if (TRANS == 'N') {
            if (UPLO == 'L') {
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    const TC temp = x[kx + j * incx];
                    if (temp != zero)
                        for (ptrdiff_t i = j + 1; i < n; ++i) x[kx + i * incx] += temp * A_(i, j);
                    if (nounit) x[kx + j * incx] *= A_(j, j);
                }
            } else {
                for (ptrdiff_t j = 0; j < n; ++j) {
                    const TC temp = x[kx + j * incx];
                    if (temp != zero)
                        for (ptrdiff_t i = 0; i < j; ++i) x[kx + i * incx] += temp * A_(i, j);
                    if (nounit) x[kx + j * incx] *= A_(j, j);
                }
            }
        } else {
            const bool conj_a = (TRANS == 'C');
            if (UPLO == 'L') {
                for (ptrdiff_t j = 0; j < n; ++j) {
                    TC temp = x[kx + j * incx];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    for (ptrdiff_t i = j + 1; i < n; ++i) {
                        const TC aij = conj_a ? cconj(A_(i, j)) : A_(i, j);
                        temp += aij * x[kx + i * incx];
                    }
                    x[kx + j * incx] = temp;
                }
            } else {
                /* Netlib ZTRMV's descending jx/ix walk (see the contiguous
                 * arm above). */
                ptrdiff_t jx = kx + (n - 1) * incx;
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    TC temp = x[jx];
                    if (nounit) temp *= (conj_a ? cconj(A_(j, j)) : A_(j, j));
                    ptrdiff_t ix = jx;
                    for (ptrdiff_t i = j - 1; i >= 0; --i) {
                        ix -= incx;
                        const TC aij = conj_a ? cconj(A_(i, j)) : A_(i, j);
                        temp += aij * x[ix];
                    }
                    x[jx] = temp;
                    jx -= incx;
                }
            }
        }
    }
}

EPBLAS_FACADE_TRMV(xtrmv, TC)

#undef A_
