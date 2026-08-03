/*
 * qsyrk_ — kind16 (REAL(KIND=16) / __float128) symmetric rank-k update:
 * the public Fortran entry and threading-orchestration half of the qsyrk
 * overlay (all the math lives in qsyrk_serial.c / qsyrk_kernel.h). Faithful
 * __float128 port of kind10 esyrk / OpenBLAS interface/syrk.c →
 * driver/level3/level3_syrk.c threading.
 *
 *   C := alpha · A · A^T + beta · C    (trans='N', A is N×K)
 *   C := alpha · A^T · A + beta · C    (trans='T', A is K×N)
 *
 * Threading: one outer `omp parallel`. The right operand (Bp) is packed once
 * per (js, ls) band under `omp single` and shared; each thread owns a
 * CONTIGUOUS slice of the M axis (the N output rows), sized by triangular AREA
 * (qtri_row_bounds) so every thread carries equal work — an equal-row split
 * caps the speedup at ~16/7 because the thread owning the fat end of the
 * triangle hogs 7/16 of the work. It then runs the MC-blocked is loop within
 * its range. The per-band UPLO clip (m_lo_eff / m_hi_eff) further trims the
 * row range, but every thread still executes every js/ls iteration so the `omp
 * single`/`omp barrier` pair stays collective. Partitioning the M axis into
 * per-thread chunks (not by MC-block count) keeps threads busy on small/thin
 * shapes.
 *
 * Nesting guard: when qsyrk_ is called from inside another routine's parallel
 * region, delegate to qsyrk_serial and open no team of our own — calling only
 * the *serial* kernel primitives means no nested team either way.
 */

#include "qsyrk_kernel.h"
#include "../common/blas_omp.h"
#include "../common/blas_char.h"
#include "../common/blas_math.h"
#include "qtri_kernel.h"
#include "qgemm_kernel.h"   /* qgemm_choose_blocks / blas_round_up */
#include "../common/epblas_facade.h"
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <ctype.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef qsyrk_TR TR;

#define MR QSYRK_MR
#define NR QSYRK_NR

static void qsyrk_core(
    char uplo, char trans,
    ptrdiff_t n, ptrdiff_t k,
    const TR *alpha_,
    const TR *a, ptrdiff_t lda,
    const TR *beta_,
    TR *c, ptrdiff_t ldc)
{
#ifdef _OPENMP
    /* Inside another team → run serial, open no region of our own. */
    if (omp_in_parallel()) {
        qsyrk_serial(uplo, trans, n, k, alpha_, a, lda, beta_, c, ldc);
        return;
    }
#endif
    const TR alpha = *alpha_, beta = *beta_;
    const char UPLO  = blas_up(uplo);
    const char TRANS = blas_up(trans);

    if (n <= 0) return;

    /* Degenerate update: pure triangular beta scale. */
    if (k == 0 || alpha == 0.0Q) {
        if (UPLO == 'U') qsyrk_beta_u(n, beta, c, ldc);
        else             qsyrk_beta_l(n, beta, c, ldc);
        return;
    }

    ptrdiff_t MC, KC, NC;
    qgemm_choose_blocks(k, &MC, &KC, &NC);

    const size_t ap_bytes = (size_t)blas_round_up(MC, MR) * (size_t)KC * sizeof(TR);
    const size_t bp_bytes = (size_t)KC * (size_t)blas_round_up(NC, NR) * sizeof(TR);

#ifdef _OPENMP
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads < 1) nthreads = 1;
#else
    ptrdiff_t nthreads = 1;
#endif

    /* SYRK does ~ N^2 · K / 2 flops; tiny-cutoff sized to match qgemm. */
    long nnk = (long)n * (long)n * (long)k;
    if (nnk < 64L * 64L * 64L) nthreads = 1;

    /* Transpose: netlib-style unpacked inner-product, embarrassingly parallel
     * over the output columns (cyclic schedule balances the triangular load; no
     * shared pack, no barrier). Same code the serial entry runs at nthreads=1.
     * beta rides each column's store, so the old serial pre-region prescale
     * pass is gone (and its work is now spread across the team). */
    if (TRANS != 'N') {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static, 1) num_threads(nthreads)
#endif
        for (ptrdiff_t j = 0; j < n; ++j)
            qsyrk_trans_col(j, UPLO, n, k, alpha, beta, a, lda, c, ldc);
        return;
    }

    /* NoTrans packed path: triangular beta pre-pass, then accumulate. */
    if (UPLO == 'U') qsyrk_beta_u(n, beta, c, ldc);
    else             qsyrk_beta_l(n, beta, c, ldc);

    /* Shared Bp, one private Ap per thread, allocated BEFORE the region: a
     * thread that skipped the loop on a failed in-region alloc would deadlock
     * the others at the Bp barrier. */
    /* Persistent grow-only thread-local pack arena (Bp | per-thread Ap slots
     * in one block, carved on the calling thread): a per-call
     * aligned_alloc+free of these mmap-threshold-sized buffers trips glibc's
     * trim heuristic and re-faults every touched page each call (see
     * etrsm_serial.c). Only the small Ap_arr pointer array stays per-call. */
    static __thread TR *g_pack = NULL;
    static __thread size_t g_pack_cap = 0;
    const size_t ap_al = (ap_bytes + 63) & ~(size_t)63;
    const size_t bp_al = (bp_bytes + 63) & ~(size_t)63;
    const size_t need  = bp_al + (size_t)nthreads * ap_al;
    if (need > g_pack_cap) {
        free(g_pack);
        size_t cap = need + (need >> 1);            /* 1.5x headroom to amortize regrow */
        cap = (cap + 63) & ~(size_t)63;
        g_pack = aligned_alloc(64, cap);
        g_pack_cap = g_pack ? cap : 0;
    }
    TR *Bp = g_pack;
    TR **Ap_arr = g_pack ? calloc((size_t)nthreads, sizeof(TR *)) : NULL;
    bool alloc_ok = (g_pack && Ap_arr);
    for (ptrdiff_t t = 0; alloc_ok && t < nthreads; ++t)
        Ap_arr[t] = (TR *)(void *)((char *)g_pack + bp_al + (size_t)t * ap_al);
    if (alloc_ok) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(nthreads)
#endif
        {
#ifdef _OPENMP
            const ptrdiff_t tid = blas_omp_thread_num();
            const ptrdiff_t nth = blas_omp_num_threads();
#else
            const ptrdiff_t tid = 0, nth = 1;
#endif
            TR *Ap = Ap_arr[tid];

            /* M-axis (= N output rows) partition into per-thread chunks, sized
             * by triangular AREA so each thread carries equal work (an equal-
             * row split caps the speedup at ~16/7 — the fat-end thread hogs
             * 7/16 of a triangular output). */
            ptrdiff_t m_lo, m_hi;
            qtri_row_bounds(UPLO, n, nth, tid, MR, &m_lo, &m_hi);

            for (ptrdiff_t js = 0; js < n; js += NC) {
                const ptrdiff_t jb = (n - js < NC) ? (n - js) : NC;

                /* UPLO clip of this thread's [m_lo, m_hi] for this js-band. */
                ptrdiff_t m_lo_eff = (UPLO == 'L' && m_lo < js) ? js : m_lo;
                ptrdiff_t m_hi_eff = (UPLO == 'U' && m_hi > js + jb) ? (js + jb) : m_hi;
                if (m_lo_eff & (MR - 1)) m_lo_eff &= ~(MR - 1);
                if (m_lo_eff < m_lo) m_lo_eff = m_lo;

                for (ptrdiff_t ls = 0; ls < k; ls += KC) {
                    const ptrdiff_t pb = (k - ls < KC) ? (k - ls) : KC;

                    /* Pack the shared Bp = the same A in OCOPY shape. */
#ifdef _OPENMP
                    #pragma omp barrier
                    #pragma omp single
#endif
                    {
                        qtri_tcopy(pb, jb, &a[(size_t)ls * lda + js], lda, Bp);
                    }
                    /* implicit barrier at end of `single` → Bp safe to read */

                    for (ptrdiff_t is = m_lo_eff; is < m_hi_eff; is += MC) {
                        const ptrdiff_t min_i = (m_hi_eff - is < MC) ? (m_hi_eff - is) : MC;

                        qtri_tcopy(pb, min_i, &a[(size_t)ls * lda + is], lda, Ap);

                        if (UPLO == 'U')
                            qsyrk_kernel_u(min_i, jb, pb, alpha, Ap, Bp,
                                           &c[(size_t)js * ldc + is], ldc,
                                           (ptrdiff_t)(is - js));
                        else
                            qsyrk_kernel_l(min_i, jb, pb, alpha, Ap, Bp,
                                           &c[(size_t)js * ldc + is], ldc,
                                           (ptrdiff_t)(is - js));
                    }
                }
            }
        }
    }

    free(Ap_arr);
}

EPBLAS_FACADE_SYRK(qsyrk, TR, TR)
