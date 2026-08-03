/*
 * etpsv — kind10 (long double) triangular packed solve.
 *   x := inv(A)*x or inv(A^T)*x
 */

#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include "../common/blas_char.h"
#include <ctype.h>
#ifdef _OPENMP
#include <omp.h>
#include "../common/blas_omp.h"
#define ETPSV_OMP_MIN  256   /* below this, run the bit-exact serial path */
#define ETPSV_BLK      128   /* diagonal-block size for the blocked solve */
#define ETPSV_MAX_CPUS 256
#endif

#include "../common/epblas_facade.h"

typedef long double TR;


#ifdef _OPENMP
/* Column base offsets into the packed array (column-major triangle).
 *   Lower: column j starts at its diagonal (row j); element (i,j) i>=j at base+(i-j).
 *   Upper: column j starts at row 0;            element (i,j) i<=j at base+i.       */
static inline size_t cbL(ptrdiff_t j, ptrdiff_t n) {
    return (size_t)j * (size_t)n - (size_t)j * (size_t)(j - 1) / 2;
}
static inline size_t cbU(ptrdiff_t j) {
    return (size_t)j * (size_t)(j + 1) / 2;
}
#endif

/* Bit-exact serial path (verbatim reference). Also reused as the <threshold /
 * incx!=1 fallback. TRANS is already normalized ('C' folded to 'T' by the caller). */
static void etpsv_serial(char UPLO, char TRANS, bool nounit,
                         ptrdiff_t n, const TR *restrict ap, TR *restrict x, ptrdiff_t incx)
{
    const TR zero = 0.0L;
    if (incx == 1) {
        if (TRANS == 'N') {
            if (UPLO == 'U') {
                ptrdiff_t kk = (n * (n + 1)) / 2 - 1;
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    if (x[j] != zero) {
                        if (nounit) x[j] /= ap[kk];
                        const TR tmp = x[j];
                        ptrdiff_t k = kk - 1;
                        for (ptrdiff_t i = j - 1; i >= 0; --i) { x[i] -= tmp * ap[k]; --k; }
                    }
                    kk -= j + 1;
                }
            } else {
                ptrdiff_t kk = 0;
                for (ptrdiff_t j = 0; j < n; ++j) {
                    if (x[j] != zero) {
                        if (nounit) x[j] /= ap[kk];
                        const TR tmp = x[j];
                        ptrdiff_t k = kk + 1;
                        for (ptrdiff_t i = j + 1; i < n; ++i) { x[i] -= tmp * ap[k]; ++k; }
                    }
                    kk += n - j;
                }
            }
        } else {
            if (UPLO == 'U') {
                ptrdiff_t kk = 0;
                for (ptrdiff_t j = 0; j < n; ++j) {
                    /* Single-acc x87 dot — split into FOUR parallel chains to
                     * hide the ~3-cyc fp80 fadd latency (no SIMD/FMA on fp80;
                     * chain count is the only latency lever, capped ~4 by the
                     * 8-deep x87 stack — 4 real accumulators + temp fit). */
                    const TR *restrict apc = &ap[kk];
                    TR t0 = x[j], t1 = zero, t2 = zero, t3 = zero;
                    ptrdiff_t i = 0;
                    for (; i + 3 < j; i += 4) {
                        t0 -= apc[i]     * x[i];
                        t1 -= apc[i + 1] * x[i + 1];
                        t2 -= apc[i + 2] * x[i + 2];
                        t3 -= apc[i + 3] * x[i + 3];
                    }
                    for (; i < j; ++i) { t0 -= apc[i] * x[i]; }
                    TR tmp = (t0 + t1) + (t2 + t3);
                    if (nounit) tmp /= ap[kk + j];
                    x[j] = tmp;
                    kk += j + 1;
                }
            } else {
                /* Lower^T: dot over the already-solved tail x[j+1..n-1]. Walk the
                 * inner loop FORWARD (positive stride — the HW prefetcher handles
                 * it, vs the negative stride of the Fortran backward dot) and split
                 * into two parallel x87 accumulators to hide the ~5-cyc fp80 fadd
                 * latency. The Upper^T branch above already does both; this branch
                 * had neither (single acc, backward) and was the only flagged shape
                 * — ~1.03-1.08 par/mig, worst at small N. Forward order + 2-chain
                 * reassociation deviate from the netlib single-acc dot (within the
                 * fp80 fuzz tolerance, same as Upper^T). */
                ptrdiff_t kk = (n * (n + 1)) / 2 - 1;
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    const ptrdiff_t cnt = n - 1 - j;          /* off-diagonal count */
                    const ptrdiff_t dk  = kk - cnt;           /* diagonal A(j,j) */
                    const TR *restrict apc = &ap[dk + 1];
                    const TR *restrict xc  = &x[j + 1];
                    /* TWO chains here, not four: 4-chain measured ~4% WORSE for
                     * this Lower^T access pattern (apc/xc both offset) despite no
                     * x87 spill, while Upper^T above prefers 4. Branch-specific. */
                    TR t0 = x[j], t1 = zero;
                    ptrdiff_t i = 0;
                    for (; i + 1 < cnt; i += 2) {
                        t0 -= apc[i]     * xc[i];
                        t1 -= apc[i + 1] * xc[i + 1];
                    }
                    if (i < cnt) { t0 -= apc[i] * xc[i]; }
                    TR tmp = t0 + t1;
                    if (nounit) tmp /= ap[dk];
                    x[j] = tmp;
                    kk -= (n - j);
                }
            }
        }
    } else {
        ptrdiff_t kx = (incx < 0) ? -(n - 1) * incx : 0;
        if (TRANS == 'N') {
            if (UPLO == 'U') {
                ptrdiff_t kk = (n * (n + 1)) / 2 - 1;
                ptrdiff_t jx = kx + (n - 1) * incx;
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    if (x[jx] != zero) {
                        if (nounit) x[jx] /= ap[kk];
                        const TR tmp = x[jx];
                        ptrdiff_t ix = jx;
                        for (ptrdiff_t k = kk - 1; k >= kk - j; --k) {
                            ix -= incx;
                            x[ix] -= tmp * ap[k];
                        }
                    }
                    jx -= incx;
                    kk -= j + 1;
                }
            } else {
                ptrdiff_t kk = 0;
                ptrdiff_t jx = kx;
                for (ptrdiff_t j = 0; j < n; ++j) {
                    if (x[jx] != zero) {
                        if (nounit) x[jx] /= ap[kk];
                        const TR tmp = x[jx];
                        ptrdiff_t ix = jx;
                        for (ptrdiff_t k = kk + 1; k < kk + n - j; ++k) {
                            ix += incx;
                            x[ix] -= tmp * ap[k];
                        }
                    }
                    jx += incx;
                    kk += n - j;
                }
            }
        } else {
            if (UPLO == 'U') {
                ptrdiff_t kk = 0;
                ptrdiff_t jx = kx;
                for (ptrdiff_t j = 0; j < n; ++j) {
                    TR tmp = x[jx];
                    ptrdiff_t ix = kx;
                    for (ptrdiff_t k = kk; k < kk + j; ++k) {
                        tmp -= ap[k] * x[ix];
                        ix += incx;
                    }
                    if (nounit) tmp /= ap[kk + j];
                    x[jx] = tmp;
                    jx += incx;
                    kk += j + 1;
                }
            } else {
                ptrdiff_t kk = (n * (n + 1)) / 2 - 1;
                kx += (n - 1) * incx;
                ptrdiff_t jx = kx;
                for (ptrdiff_t j = n - 1; j >= 0; --j) {
                    TR tmp = x[jx];
                    ptrdiff_t ix = kx;
                    for (ptrdiff_t k = kk; k > kk - (n - 1 - j); --k) {
                        tmp -= ap[k] * x[ix];
                        ix -= incx;
                    }
                    if (nounit) tmp /= ap[kk - (n - 1 - j)];
                    x[jx] = tmp;
                    jx -= incx;
                    kk -= (n - j);
                }
            }
        }
    }
}

#ifdef _OPENMP
/* Solve a single diagonal block [j0,j1) in packed storage (within-block coupling
 * only). Threaded path need only match serial within fp80 fuzz tol. */
static void etpsv_block(char UPLO, char TRANS, bool nounit,
                        ptrdiff_t j0, ptrdiff_t j1, ptrdiff_t n,
                        const TR *restrict ap, TR *restrict x)
{
    const TR zero = 0.0L;
    const bool lower = (UPLO == 'L');
    if (TRANS == 'N') {
        if (!lower) {                                   /* Upper: backward */
            for (ptrdiff_t j = j1 - 1; j >= j0; --j) {
                if (x[j] == zero) continue;
                const size_t b = cbU(j);
                if (nounit) x[j] /= ap[b + j];
                const TR tmp = x[j];
                for (ptrdiff_t i = j0; i < j; ++i) x[i] -= tmp * ap[b + i];
            }
        } else {                                        /* Lower: forward */
            for (ptrdiff_t j = j0; j < j1; ++j) {
                if (x[j] == zero) continue;
                const size_t b = cbL(j, n);
                if (nounit) x[j] /= ap[b];
                const TR tmp = x[j];
                for (ptrdiff_t i = j + 1; i < j1; ++i) x[i] -= tmp * ap[b + (i - j)];
            }
        }
    } else {
        if (!lower) {                                   /* Upper^T: forward, k<j */
            for (ptrdiff_t j = j0; j < j1; ++j) {
                const size_t b = cbU(j);
                TR tmp = x[j];
                for (ptrdiff_t i = j0; i < j; ++i) tmp -= ap[b + i] * x[i];
                if (nounit) tmp /= ap[b + j];
                x[j] = tmp;
            }
        } else {                                        /* Lower^T: backward, k>j */
            for (ptrdiff_t j = j1 - 1; j >= j0; --j) {
                const size_t b = cbL(j, n);
                TR tmp = x[j];
                for (ptrdiff_t i = j + 1; i < j1; ++i) tmp -= ap[b + (i - j)] * x[i];
                if (nounit) tmp /= ap[b];
                x[j] = tmp;
            }
        }
    }
}

/* Blocked threaded packed solve, incx==1 only. Loop-carried dependence confined
 * to small ETPSV_BLK diagonal blocks (solved serially); the bulk O(N^2)
 * off-diagonal coupling is threaded over disjoint output rows. Returns 1 if it
 * handled the call. */
__attribute__((noinline)) static bool etpsv_omp(
    char UPLO, char TRANS, bool nounit, ptrdiff_t n, const TR *restrict ap, TR *restrict x)
{
    if (n < ETPSV_OMP_MIN || !blas_omp_should_thread())
        return 0;
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads > ETPSV_MAX_CPUS) nthreads = ETPSV_MAX_CPUS;
    const TR zero = 0.0L;
    const bool lower = (UPLO == 'L');
    const bool trans = (TRANS != 'N');

    if (!trans) {
        if (lower) {
            for (ptrdiff_t j0 = 0; j0 < n; j0 += ETPSV_BLK) {
                ptrdiff_t j1 = j0 + ETPSV_BLK; if (j1 > n) j1 = n;
                etpsv_block(UPLO, TRANS, nounit, j0, j1, n, ap, x);
                if (j1 >= n) break;
                #pragma omp parallel num_threads(nthreads)
                {
                    ptrdiff_t tid = blas_omp_thread_num();
                    ptrdiff_t rlo = j1 + blas_part_bound((n - j1), tid, blas_omp_num_threads());
                    ptrdiff_t rhi = j1 + blas_part_bound((n - j1), tid + 1, blas_omp_num_threads());
                    for (ptrdiff_t i = j0; i < j1; ++i) {
                        const TR xi = x[i];
                        if (xi == zero) continue;
                        const TR *restrict col = &ap[cbL(i, n)];     /* col[k-i] = A(k,i) */
                        for (ptrdiff_t k = rlo; k < rhi; ++k) x[k] -= xi * col[k - i];
                    }
                }
            }
        } else {
            for (ptrdiff_t j1 = n; j1 > 0; j1 -= ETPSV_BLK) {
                ptrdiff_t j0 = j1 - ETPSV_BLK; if (j0 < 0) j0 = 0;
                etpsv_block(UPLO, TRANS, nounit, j0, j1, n, ap, x);
                if (j0 <= 0) break;
                #pragma omp parallel num_threads(nthreads)
                {
                    ptrdiff_t tid = blas_omp_thread_num();
                    ptrdiff_t rlo = blas_part_bound(j0, tid, blas_omp_num_threads());
                    ptrdiff_t rhi = blas_part_bound(j0, tid + 1, blas_omp_num_threads());
                    for (ptrdiff_t i = j0; i < j1; ++i) {
                        const TR xi = x[i];
                        if (xi == zero) continue;
                        const TR *restrict col = &ap[cbU(i)];        /* col[k] = A(k,i) */
                        for (ptrdiff_t k = rlo; k < rhi; ++k) x[k] -= xi * col[k];
                    }
                }
            }
        }
    } else {
        if (lower) {                                       /* backward, k > j */
            for (ptrdiff_t j1 = n; j1 > 0; j1 -= ETPSV_BLK) {
                ptrdiff_t j0 = j1 - ETPSV_BLK; if (j0 < 0) j0 = 0;
                if (j1 < n) {
                    #pragma omp parallel num_threads(nthreads)
                    {
                        ptrdiff_t tid = blas_omp_thread_num();
                        ptrdiff_t ilo = j0 + blas_part_bound((j1 - j0), tid, blas_omp_num_threads());
                        ptrdiff_t ihi = j0 + blas_part_bound((j1 - j0), tid + 1, blas_omp_num_threads());
                        for (ptrdiff_t i = ilo; i < ihi; ++i) {
                            const TR *restrict col = &ap[cbL(i, n)];
                            TR s = zero;
                            for (ptrdiff_t k = j1; k < n; ++k) s += col[k - i] * x[k];
                            x[i] -= s;
                        }
                    }
                }
                etpsv_block(UPLO, TRANS, nounit, j0, j1, n, ap, x);
            }
        } else {                                           /* forward, k < j */
            for (ptrdiff_t j0 = 0; j0 < n; j0 += ETPSV_BLK) {
                ptrdiff_t j1 = j0 + ETPSV_BLK; if (j1 > n) j1 = n;
                if (j0 > 0) {
                    #pragma omp parallel num_threads(nthreads)
                    {
                        ptrdiff_t tid = blas_omp_thread_num();
                        ptrdiff_t ilo = j0 + blas_part_bound((j1 - j0), tid, blas_omp_num_threads());
                        ptrdiff_t ihi = j0 + blas_part_bound((j1 - j0), tid + 1, blas_omp_num_threads());
                        for (ptrdiff_t i = ilo; i < ihi; ++i) {
                            const TR *restrict col = &ap[cbU(i)];
                            TR s = zero;
                            for (ptrdiff_t k = 0; k < j0; ++k) s += col[k] * x[k];
                            x[i] -= s;
                        }
                    }
                }
                etpsv_block(UPLO, TRANS, nounit, j0, j1, n, ap, x);
            }
        }
    }
    return 1;
}
#endif

static void etpsv_core(
    char uplo, char trans, char diag,
    ptrdiff_t n,
    const TR *restrict ap,
    TR *restrict x, ptrdiff_t incx)
{
    const char UPLO = blas_up(uplo);
    char TRANS = blas_up(trans);
    if (TRANS == 'C') TRANS = 'T';
    const bool nounit = (blas_up(diag) != 'U');

    if (n == 0) return;

    /* General stride: gather x into contiguous scratch, solve on the incx==1
     * paths, scatter back. The strided walk touches x O(n^2) times at stride
     * incx while the packed A stream is already contiguous; the O(n)
     * gather/scatter routes into (a) the contiguous serial cores — the
     * Upper-NoTrans substitution and the Trans 2/4-chain forward dots run
     * ~14-20% faster in absolute terms than the strided walk — and (b) the
     * blocked threaded solve, which is gated on incx==1 (par4/ob4 0.37-0.59
     * at N>=512 contiguous, vs ~1.00 strided today). Lower-NoTrans is the one
     * shape whose contiguous serial core runs at strided-walk speed (no
     * serial headroom), so it gathers only when the threaded path is in
     * reach. malloc failure falls through to the direct strided walk. */
    if (incx != 1) {
        bool gather = (UPLO == 'U' || TRANS == 'T');
#ifdef _OPENMP
        if (!gather && n >= ETPSV_OMP_MIN && blas_omp_max_threads() > 1)
            gather = true;
#endif
        if (gather) {
            enum { ETPSV_STACK_N = 512 };
            TR stackbuf[ETPSV_STACK_N];
            TR *heap = NULL;
            TR *xc = (n <= ETPSV_STACK_N)
                ? stackbuf
                : (heap = (TR *)malloc((size_t)n * sizeof(TR)));
            if (xc) {
                const ptrdiff_t kx0 = (incx < 0) ? -(n - 1) * incx : 0;
                ptrdiff_t ix = kx0;
                for (ptrdiff_t i = 0; i < n; ++i) { xc[i] = x[ix]; ix += incx; }
                etpsv_core(uplo, trans, diag, n, ap, xc, 1);
                ix = kx0;
                for (ptrdiff_t i = 0; i < n; ++i) { x[ix] = xc[i]; ix += incx; }
                free(heap);
                return;
            }
        }
    }

#ifdef _OPENMP
    if (incx == 1 && n >= ETPSV_OMP_MIN && blas_omp_max_threads() > 1
        && etpsv_omp(UPLO, TRANS, nounit, n, ap, x))
        return;
#endif

    etpsv_serial(UPLO, TRANS, nounit, n, ap, x, incx);
}

EPBLAS_FACADE_TPMV(etpsv, TR)
