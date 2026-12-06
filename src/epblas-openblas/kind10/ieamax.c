/*
 * ieamax — kind10 port of OpenBLAS idamax.
 *
 * Returns 1-based index of first element with maximum absolute value.
 * Bails on n<1 or incx<=0 (returns 0). For n==1 returns 1.
 */
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef long double T;

#include "eblas_tuning.h"

static inline T t_abs(T a) { return __builtin_fabsl(a); }  /* branchless x87 fabs */

static void iamax_kernel(ptrdiff_t n, const T *x, ptrdiff_t incx,
                         ptrdiff_t *out_idx, T *out_max)
{
    /* 0-based index within this slice; caller converts to 1-based global */
    T m = t_abs(x[0]);
    ptrdiff_t imax = 0;
    if (incx == 1) {
        for (ptrdiff_t i = 1; i < n; ++i) {
            T a = t_abs(x[i]);
            if (a > m) { m = a; imax = i; }
        }
    } else {
        for (ptrdiff_t i = 1; i < n; ++i) {
            T a = t_abs(x[i*incx]);
            if (a > m) { m = a; imax = i; }
        }
    }
    *out_idx = imax;
    *out_max = m;
}

int ieamax_(const int *N, const T *x, const int *INCX)
{
    ptrdiff_t n    = (ptrdiff_t)(*N);
    ptrdiff_t incx = (ptrdiff_t)(*INCX);

    if (n < 1 || incx <= 0) return 0;
    if (n == 1) return 1;

#ifdef _OPENMP
    if (n > MULTI_THREAD_MINIMAL) {
        int nthreads = omp_get_max_threads();
        if (nthreads > 1) {
            if (nthreads > L1_PARTIAL_MAX_THREADS) nthreads = L1_PARTIAL_MAX_THREADS;
            ptrdiff_t pidx[L1_PARTIAL_MAX_THREADS]; T pmax[L1_PARTIAL_MAX_THREADS];
            for (int i = 0; i < L1_PARTIAL_MAX_THREADS; ++i) { pidx[i] = -1; pmax[i] = 0.0L; }
            #pragma omp parallel num_threads(nthreads)
            {
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
                ptrdiff_t chunk = (n + nth - 1) / nth;
                ptrdiff_t start = (ptrdiff_t)tid * chunk;
                ptrdiff_t end   = start + chunk;
                if (end > n) end = n;
                /* A slice after the first must not open on a NaN magnitude: the
                 * kernel seeds from its first element and `a > NaN` is never
                 * true, so the rest of the slice would go unseen. Skip leading
                 * NaNs, as the serial scan passes over any NaN that is not x[0]. */
                if (tid > 0)
                    while (start < end && x[start * incx] != x[start * incx]) ++start;
                if (start < end) {
                    ptrdiff_t li; T lm;
                    iamax_kernel(end - start, x + start * incx, incx, &li, &lm);
                    pidx[tid] = start + li;
                    pmax[tid] = lm;
                }
            }
            /* First-wins on ties matches the Fortran reference (i>max). */
            ptrdiff_t gidx = 0;
            T gmax = 0.0L;  /* value never read: `first` forces the first
                             * valid slot to overwrite it */
            int first = 1;
            for (int i = 0; i < nthreads; ++i) {
                if (pidx[i] < 0) continue;
                if (first || pmax[i] > gmax) {
                    gmax = pmax[i]; gidx = pidx[i]; first = 0;
                }
            }
            return (int)(gidx + 1);
        }
    }
#endif
    ptrdiff_t li; T lm;
    iamax_kernel(n, x, incx, &li, &lm);
    return (int)(li + 1);
}
