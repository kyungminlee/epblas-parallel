/*
 * espr — kind10 port of OpenBLAS dspr.  Packed symmetric rank-1 update.
 *
 *   A := alpha * x * x^T + A    (A is N x N symmetric, packed storage)
 *
 * Packed layout (0-based):
 *   UPLO='U': ap[i + j*(j+1)/2] holds A(i,j) for i <= j
 *             (column j has j+1 elements starting at j*(j+1)/2)
 *   UPLO='L': ap[i + j*(2*N - j - 1)/2] holds A(i,j) for i >= j
 *             (column j has N-j elements starting at j*(2*N-j+1)/2)
 *
 * Threaded path mirrors driver/level2/spr_thread.c: sqrt-balanced
 * contiguous column-stripe partition (mask=7, min-width 16). Each thread
 * writes a disjoint column stripe; no reduction needed. UPPER reverse-
 * mapped (small widths at the bottom), LOWER forward-mapped.
 *
 * Fortran ABI:  subroutine espr(uplo, n, alpha, x, incx, ap)
 */

#include <stddef.h>
#include <ctype.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef long double T;

/* Family-tuned threading gate (packed/symmetric L2) — overrides the
 * shared L1 default in eblas_tuning.h. */
#define MULTI_THREAD_MINIMAL 16384
#include "eblas_tuning.h"

static int syr_partition(int upper, ptrdiff_t n, int nthreads,
                         int mask, int min_width,
                         ptrdiff_t *m_from, ptrdiff_t *m_to)
{
    ptrdiff_t w[MAX_PARTITION_CPUS];
    int num_cpu = 0;
    double dnum = (double)n * (double)n / (double)nthreads;
    ptrdiff_t i = 0;
    while (i < n) {
        ptrdiff_t width;
        if (nthreads - num_cpu > 1) {
            double di = (double)(n - i);
            double rad = di * di - dnum;
            if (rad > 0.0) width = (ptrdiff_t)(-sqrt(rad) + di);
            else           width = n - i;
            width = (width + mask) & ~(ptrdiff_t)mask;
            if (width < min_width) width = min_width;
            if (width > n - i)     width = n - i;
        } else {
            width = n - i;
        }
        w[num_cpu] = width;
        num_cpu++;
        i += width;
        if (num_cpu >= MAX_PARTITION_CPUS) break;
    }
    if (!upper) {
        ptrdiff_t cum = 0;
        for (int k = 0; k < num_cpu; ++k) {
            m_from[k] = cum;
            cum += w[k];
            m_to[k] = cum;
        }
    } else {
        ptrdiff_t cum = n;
        for (int k = 0; k < num_cpu; ++k) {
            m_to[k] = cum;
            cum -= w[k];
            m_from[k] = cum;
        }
    }
    return num_cpu;
}

void espr_(const char *UPLO, const int *N, const T *ALPHA,
           const T *x, const int *INCX, T *ap)
{
    ptrdiff_t n    = (ptrdiff_t)(*N);
    ptrdiff_t incx = (ptrdiff_t)(*INCX);
    T alpha = *ALPHA;

    if (n == 0 || alpha == 0.0L) return;

    int upper = (toupper((unsigned char)*UPLO) == 'U');

    if (incx < 0) x -= (n - 1) * incx;

    if (incx == 1) {
#ifdef _OPENMP
        int nthreads = 1;
        if (n * n > MULTI_THREAD_MINIMAL) nthreads = omp_get_max_threads();
        if (nthreads > MAX_PARTITION_CPUS) nthreads = MAX_PARTITION_CPUS;
        if (nthreads > 1) {
            ptrdiff_t mf[MAX_PARTITION_CPUS], mt[MAX_PARTITION_CPUS];
            int num_cpu = syr_partition(upper, n, nthreads, 7, 16, mf, mt);
            if (num_cpu > 1) {
                /* Worksharing over the slice index, not tid-indexing: num_threads() is a
                 * request, and an omp-for still runs every slice when the delivered team
                 * is short (OMP_DYNAMIC, OMP_THREAD_LIMIT, nested region). Same slices,
                 * same slots, same order: bit-identical to the full-team result. */
                #pragma omp parallel for schedule(static, 1) num_threads(num_cpu)
                for (int t = 0; t < num_cpu; ++t)
                {
                    ptrdiff_t m_from = mf[t];
                    ptrdiff_t m_to   = mt[t];
                    if (upper) {
                        for (ptrdiff_t j = m_from; j < m_to; ++j) {
                            T tj = alpha * x[j];
                            if (tj == 0.0L) continue;
                            T *aj = &ap[(size_t)j * (size_t)(j + 1) / 2];
                            for (ptrdiff_t i = 0; i <= j; ++i) aj[i] += tj * x[i];
                        }
                    } else {
                        for (ptrdiff_t j = m_from; j < m_to; ++j) {
                            T tj = alpha * x[j];
                            if (tj == 0.0L) continue;
                            T *aj = &ap[(size_t)j * (size_t)(2 * n - j - 1) / 2];
                            for (ptrdiff_t i = j; i < n; ++i) aj[i] += tj * x[i];
                        }
                    }
                }
                return;
            }
        }
#endif
        if (upper) {
            for (ptrdiff_t j = 0; j < n; ++j) {
                T t = alpha * x[j];
                if (t == 0.0L) continue;
                T *aj = &ap[(size_t)j * (size_t)(j + 1) / 2];
                for (ptrdiff_t i = 0; i <= j; ++i) aj[i] += t * x[i];
            }
        } else {
            for (ptrdiff_t j = 0; j < n; ++j) {
                T t = alpha * x[j];
                if (t == 0.0L) continue;
                T *aj = &ap[(size_t)j * (size_t)(2 * n - j - 1) / 2];
                for (ptrdiff_t i = j; i < n; ++i) aj[i] += t * x[i];
            }
        }
    } else {
        if (upper) {
            for (ptrdiff_t j = 0; j < n; ++j) {
                T t = alpha * x[j * incx];
                if (t == 0.0L) continue;
                T *aj = &ap[(size_t)j * (size_t)(j + 1) / 2];
                ptrdiff_t ix = 0;
                for (ptrdiff_t i = 0; i <= j; ++i) { aj[i] += t * x[ix]; ix += incx; }
            }
        } else {
            for (ptrdiff_t j = 0; j < n; ++j) {
                T t = alpha * x[j * incx];
                if (t == 0.0L) continue;
                T *aj = &ap[(size_t)j * (size_t)(2 * n - j - 1) / 2];
                ptrdiff_t ix = j * incx;
                for (ptrdiff_t i = j; i < n; ++i) { aj[i] += t * x[ix]; ix += incx; }
            }
        }
    }
}
