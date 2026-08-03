/*
 * xherk_ / xherk_64_ — kind16 complex (__complex128) Hermitian rank-k update:
 * the public Fortran entries (LP64 + ILP64 facades over a shared ptrdiff_t
 * core) and threading-orchestration half of the xherk overlay (all the math
 * lives in xherk_serial.c + the shared xl3_complex.c substrate). Faithful port
 * of OpenBLAS ZHERK interface/syrk.c → level3_syrk.c threading, run as the
 * SINGLE-PRODUCT special case of the xher2k packed-GEMM nest.
 *
 *   C := alpha·A·Aᴴ + beta·C   (trans='N', A is N×K)
 *   C := alpha·Aᴴ·A + beta·C   (trans='C', A is K×N)
 *
 * alpha and beta are REAL, C is HERMITIAN: only the UPLO triangle is touched
 * and the diagonal stays real on output.
 *
 * Threading: one outer `omp parallel`. The single right operand (Bp = A in
 * B-shape, conjugated per TRANS) is packed once per (js, ls) band under
 * `omp single` and shared; each thread owns a CONTIGUOUS slice of the M axis
 * (the N output rows, m_chunk = ceil(N/nth) rounded to MR) and runs the
 * MC-blocked is loop within it, packing its own Ap and doing one kernel pass.
 * The per-band UPLO clip trims each thread's row range, but every thread still
 * executes every js/ls iteration so the `single`/`barrier` pair stays
 * collective.
 *
 * Conjugation is absorbed at pack time: TRANS='N' conjugates the Bp side,
 * TRANS='C' conjugates the Ap side. alpha is real, so there is no conj(alpha)
 * second pass.
 *
 * Nesting guard: when the core is called from inside another routine's parallel
 * region, delegate to xherk_serial and open no team of our own.
 *
 * Public ABI is complex (__complex128 A/C) + real (__float128 alpha/beta); the
 * core reinterprets to interleaved (re,im) __float128 storage, ld-args, k, n and
 * offset in COMPLEX elements, so every internal pointer step is ×2.
 */

#include "xherk_kernel.h"
#include "../common/blas_omp.h"
#include "../common/blas_char.h"
#include "../common/blas_math.h"
#include "xl3_complex.h"
#include "../common/epblas_facade.h"
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <ctype.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef xherk_TC TC;
typedef xherk_TR TR;

#define MR QBLAS_XGEMM_MR
#define NR QBLAS_XGEMM_NR


static void xherk_core(
    char uplo, char trans,
    ptrdiff_t n, ptrdiff_t k,
    const TR *alpha_,
    const TC *a_c, ptrdiff_t lda,
    const TR *beta_,
    TC *c_c, ptrdiff_t ldc)
{
#ifdef _OPENMP
    /* Inside another team → run serial, open no region of our own. */
    if (omp_in_parallel()) {
        xherk_serial(uplo, trans, n, k, alpha_, a_c, lda, beta_, c_c, ldc);
        return;
    }
#endif
    /* Reinterpret the complex ABI as interleaved (re,im) __float128 storage. */
    const TR *a = (const TR *)a_c;
    TR *c = (TR *)c_c;
    const TR alphar = *alpha_;       /* real alpha; imag is identically 0 */
    const TR beta_r = *beta_;
    const char UPLO  = blas_up(uplo);
    const char TRANS = blas_up(trans);

    if (n <= 0) return;

    if (UPLO == 'U') qblas_xherk_beta_u(n, beta_r, c, ldc);
    else             qblas_xherk_beta_l(n, beta_r, c, ldc);

    if (k == 0 || alphar == 0.0Q) return;

    ptrdiff_t MC0, KC0, NC0;
    qblas_xgemm_blocks(&MC0, &KC0, &NC0);
    ptrdiff_t MC = MC0, KC = KC0, NC = NC0;

    if (k <= KC) {
        const long L2_TARGET_BYTES = 256L * 1024L;
        long target_mc = L2_TARGET_BYTES / ((long)k * 2L * (long)sizeof(TR));
        if (target_mc > MC) {
            if (target_mc > 4L * MC0) target_mc = 4L * MC0;
            MC = blas_round_up((ptrdiff_t)target_mc, MR);
            if (MC < MC0) MC = MC0;
        }
    }

    /* Conjugation absorbed at pack time (upstream GEMM_KERNEL_R/_L choice):
     *   TRANS='N' → conjugate Bp;  TRANS='C' → conjugate Ap. */
    const bool conj_a_pack = (TRANS == 'C') ? 1 : 0;
    const bool conj_b_pack = (TRANS == 'N') ? 1 : 0;

    const size_t ap_bytes = (size_t)blas_round_up(MC, MR) * (size_t)KC * 2 * sizeof(TR);
    const size_t bp_bytes = (size_t)KC * (size_t)blas_round_up(NC, NR) * 2 * sizeof(TR);

#ifdef _OPENMP
    ptrdiff_t nthreads = blas_omp_max_threads();
    if (nthreads < 1) nthreads = 1;
#else
    ptrdiff_t nthreads = 1;
#endif

    long nnk = (long)n * (long)n * (long)k;
    if (nnk < 64L * 64L * 64L) nthreads = 1;

    /* One shared B-pack, one private A-pack per thread, all allocated BEFORE
     * the region: a thread that skipped the loop on a failed in-region alloc
     * would deadlock the others at the Bp barrier. */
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

            /* M-axis (= N output rows) partition into per-thread chunks. */
            const ptrdiff_t m_chunk = blas_round_up((n + nth - 1) / nth, MR);
            const ptrdiff_t m_lo = tid * m_chunk;
            ptrdiff_t m_hi = m_lo + m_chunk;
            if (m_hi > n) m_hi = n;

            for (ptrdiff_t js = 0; js < n; js += NC) {
                const ptrdiff_t jb = (n - js < NC) ? (n - js) : NC;

                ptrdiff_t m_lo_eff = (UPLO == 'L' && m_lo < js) ? js : m_lo;
                ptrdiff_t m_hi_eff = (UPLO == 'U' && m_hi > js + jb) ? (js + jb) : m_hi;
                if (m_lo_eff & (MR - 1)) m_lo_eff &= ~(MR - 1);
                if (m_lo_eff < m_lo) m_lo_eff = m_lo;

                for (ptrdiff_t ls = 0; ls < k; ls += KC) {
                    const ptrdiff_t pb = (k - ls < KC) ? (k - ls) : KC;

#ifdef _OPENMP
                    #pragma omp barrier
                    #pragma omp single
#endif
                    {
                        if (TRANS == 'N')
                            qblas_xgemm_tcopy(pb, jb, conj_b_pack, &a[((size_t)ls * lda + js) * 2], lda, Bp);
                        else
                            qblas_xgemm_ncopy(pb, jb, conj_b_pack, &a[((size_t)js * lda + ls) * 2], lda, Bp);
                    }
                    /* implicit barrier at end of `single` → Bp safe to read */

                    for (ptrdiff_t is = m_lo_eff; is < m_hi_eff; is += MC) {
                        const ptrdiff_t min_i = (m_hi_eff - is < MC) ? (m_hi_eff - is) : MC;

                        if (TRANS == 'N')
                            qblas_xgemm_tcopy(pb, min_i, conj_a_pack, &a[((size_t)ls * lda + is) * 2], lda, Ap);
                        else
                            qblas_xgemm_ncopy(pb, min_i, conj_a_pack, &a[((size_t)is * lda + ls) * 2], lda, Ap);

                        TR *cij = &c[((size_t)js * ldc + is) * 2];
                        const ptrdiff_t off = is - js;

                        /* Single pass: alpha·A·Aᴴ + single-add Hermitian merge. */
                        if (UPLO == 'U')
                            qblas_xherk_kernel_u(min_i, jb, pb, alphar, 0.0Q, Ap, Bp, cij, ldc, off);
                        else
                            qblas_xherk_kernel_l(min_i, jb, pb, alphar, 0.0Q, Ap, Bp, cij, ldc, off);
                    }
                }
            }
        }
    }

    free(Ap_arr);
}

/* Emit xherk_ (LP64) + xherk_64_ (ILP64) around the shared ptrdiff_t core.
 * alpha/beta=real (TR=__float128), matrices=complex (TC=__complex128) —
 * mirrors kind10 yherk's EPBLAS_FACADE_SYRK(yherk, TR, TC). */
EPBLAS_FACADE_SYRK(xherk, TR, TC)
