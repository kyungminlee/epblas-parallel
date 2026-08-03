/*
 * etri_kernel — the ob-convention L3 GEMM substrate shared by the kind10
 * (REAL(KIND=10) / long double) triangular routines (etrsm, etrmm): a
 * private MR=NR=2 GEMM micro-kernel, its ncopy/tcopy packers, and a
 * zero-then-accumulate "store" variant. Faithful ports of OpenBLAS
 * kernel/generic/gemm{kernel,_ncopy,_tcopy}_2.c.
 *
 * These are NOT par's egemm primitives: a triangular solve/trmm and its
 * trailing GEMM share one packed diagonal-block buffer at MR/NR granularity,
 * and OpenBLAS's contiguous-odd-tail packing convention is baked into the
 * packer ↔ kernel pair. par's egemm zero-pads odd tails at stride MR, so its
 * kernel reads those bytes differently. See etri_kernel.h for the full
 * rationale.
 *
 *   - etri_gemm_kernel:  C += alpha·Ap·Bp over one packed (bm,bn,bk) tile.
 *   - etri_kernel_store: C := alpha·Ap·Bp (zero C then accumulate).
 *   - etri_{n,t}copy:    pack a plain (non-triangular) A/B slab.
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>       /* sqrt — etri_row_bounds quadratic */

#include "etri_kernel.h"

typedef etri_TR TR;

/* Cold abort path for the pack-scratch overrun guards (etri_kernel.h) —
 * out of line so the inline check carries only a compare and a call. */
void etri_pack_guard_fail(const char *where)
{
    fprintf(stderr,
            "epblas-parallel: %s: pack scratch overrun detected "
            "(poisoned segment tail was overwritten)\n", where);
    abort();
}

/* Register-tile dims — must match the triangular packers' packed layout. */
#define MR 2
#define NR 2

/* The shared kernel body (etri_gemm_body) lives in etri_kernel.h so the
 * trsm solve kernel can instantiate its own same-TU copy; the `C += (-1)·r`
 * vs `C -= r` equivalence is exact in fp80 (negation is exact, subtraction
 * carries the single identical rounding), and the elided multiply is
 * amortized over bk, so it is the small-N (shallow trailing-GEMM) cost that
 * closes the uniform ~4% par/ob gap at N=64. */

/* General C += alpha·Ap·Bp. Instantiates the body with negate=0, so the
 * subtract path folds away — this function is byte-for-byte the original
 * (etrmm and any non-(-1) alpha caller land here, unchanged). */
void etri_gemm_kernel(ptrdiff_t bm, ptrdiff_t bn, ptrdiff_t bk,
                        TR alpha,
                        const TR *Ap,
                        const TR *Bp,
                        TR *C, ptrdiff_t ldc)
{
    etri_gemm_body(bm, bn, bk, alpha, false, Ap, Bp, C, ldc);
}

/* C -= Ap·Bp — the alpha = -1 trailing update every triangular solve/trmm
 * driver issues. A SEPARATE function (not a branch inside etri_gemm_kernel):
 * instantiating the body with the compile-time negate=1 folds the per-element
 * `alpha *` multiply and its alpha reload down to a bare `fsubp`, so this
 * function is no larger than the original. Routing the solve's calls here
 * (rather than dispatching on `alpha == -1` inside one fattened kernel) keeps
 * each kernel compact — carrying both store paths in one function bloats it
 * and regressed the icache-bound small-N cells. This is what OpenBLAS gets
 * for free via IPA constant-propagation (its solve and GEMM share a TU); we
 * do it explicitly across the etri_kernel.c boundary. */
void etri_gemm_kernel_msub(ptrdiff_t bm, ptrdiff_t bn, ptrdiff_t bk,
                           const TR *Ap, const TR *Bp,
                           TR *C, ptrdiff_t ldc)
{
    etri_gemm_body(bm, bn, bk, -1.0L, true, Ap, Bp, C, ldc);
}

void etri_ncopy(ptrdiff_t m, ptrdiff_t n,
                       const TR *a, ptrdiff_t lda,
                       TR *b)
{
    const TR *a_off = a;
    TR *b_off = b;
    ptrdiff_t j = n >> 1;

    while (j > 0) {
        const TR *a_off1 = a_off;
        const TR *a_off2 = a_off + lda;
        a_off += 2 * lda;

        ptrdiff_t i = m >> 2;
        while (i > 0) {
            b_off[0] = a_off1[0]; b_off[1] = a_off2[0];
            b_off[2] = a_off1[1]; b_off[3] = a_off2[1];
            b_off[4] = a_off1[2]; b_off[5] = a_off2[2];
            b_off[6] = a_off1[3]; b_off[7] = a_off2[3];
            a_off1 += 4;
            a_off2 += 4;
            b_off += 8;
            --i;
        }
        for (i = m & 3; i > 0; --i) {
            b_off[0] = a_off1[0];
            b_off[1] = a_off2[0];
            ++a_off1;
            ++a_off2;
            b_off += 2;
        }
        --j;
    }

    if (n & 1) {
        ptrdiff_t i = m >> 3;
        while (i > 0) {
            b_off[0] = a_off[0]; b_off[1] = a_off[1];
            b_off[2] = a_off[2]; b_off[3] = a_off[3];
            b_off[4] = a_off[4]; b_off[5] = a_off[5];
            b_off[6] = a_off[6]; b_off[7] = a_off[7];
            a_off += 8;
            b_off += 8;
            --i;
        }
        for (i = m & 7; i > 0; --i) {
            *b_off++ = *a_off++;
        }
    }
}

void etri_tcopy(ptrdiff_t m, ptrdiff_t n,
                       const TR *a, ptrdiff_t lda,
                       TR *b)
{
    const TR *a_off = a;
    TR *b_off = b;
    TR *b_off2 = b + m * (n & ~(ptrdiff_t)1);

    ptrdiff_t i = m >> 1;
    while (i > 0) {
        const TR *a_off1 = a_off;
        const TR *a_off2 = a_off + lda;
        a_off += 2 * lda;

        TR *b_off1 = b_off;
        b_off += 4;

        ptrdiff_t j = n >> 1;
        while (j > 0) {
            b_off1[0] = a_off1[0];
            b_off1[1] = a_off1[1];
            b_off1[2] = a_off2[0];
            b_off1[3] = a_off2[1];
            a_off1 += 2;
            a_off2 += 2;
            b_off1 += m * 2;
            --j;
        }
        if (n & 1) {
            b_off2[0] = a_off1[0];
            b_off2[1] = a_off2[0];
            b_off2 += 2;
        }
        --i;
    }

    if (m & 1) {
        ptrdiff_t j = n >> 1;
        while (j > 0) {
            b_off[0] = a_off[0];
            b_off[1] = a_off[1];
            a_off += 2;
            b_off += m * 2;
            --j;
        }
        if (n & 1) {
            b_off2[0] = a_off[0];
        }
    }
}

/* C := alpha·Ap·Bp (overwrite): zero the tile, then accumulate via the
 * shared kernel. OpenBLAS uses GEMM_KERNEL with beta=0 for off-diagonal
 * sub-tiles inside the TRMM driver; etri_gemm_kernel only accumulates. */
void etri_kernel_store(ptrdiff_t bm, ptrdiff_t bn, ptrdiff_t bk, TR alpha,
                       const TR *Ap, const TR *Bp, TR *C, ptrdiff_t ldc)
{
    for (ptrdiff_t j = 0; j < bn; ++j) {
        TR *cj = C + j * ldc;
        for (ptrdiff_t i = 0; i < bm; ++i) cj[i] = 0;
    }
    etri_gemm_kernel(bm, bn, bk, alpha, Ap, Bp, C, ldc);
}

/* ── Area-balanced triangular row partition ────────────────────────────
 * Port of kind16's qtri_row_bounds (pure double/ptrdiff_t math, type-
 * independent). The cumulative triangular work above row r is:
 *   'U':  W(r) = Σ_{i<r}(N-i) = r·N - r(r-1)/2      (row i has N-i cols)
 *   'L':  W(r) = Σ_{i<r}(i+1) = r(r+1)/2            (row i has i+1 cols)
 * both with total T = N(N+1)/2. Thread t's lower boundary is the r solving
 * W(r) = (t/nth)·T, i.e. the positive root of a quadratic. Rounding each
 * boundary independently to MR keeps the sequence monotone (W is increasing),
 * so the per-thread ranges still tile [0,N) exactly. */
static ptrdiff_t tri_boundary(char uplo, ptrdiff_t n, ptrdiff_t nth,
                              ptrdiff_t t, ptrdiff_t mr)
{
    if (t <= 0)   return 0;
    if (t >= nth) return n;

    const double total  = (double)n * (double)(n + 1) * 0.5;
    const double target = total * (double)t / (double)nth;

    double r;
    if (uplo == 'U') {
        /* r² - (2N+1)r + 2·target = 0, take the smaller root (r ≤ N). */
        const double b = 2.0 * (double)n + 1.0;
        double disc = b * b - 8.0 * target;
        if (disc < 0.0) disc = 0.0;
        r = (b - sqrt(disc)) * 0.5;
    } else {
        /* r² + r - 2·target = 0. */
        r = (-1.0 + sqrt(1.0 + 8.0 * target)) * 0.5;
    }

    ptrdiff_t rr = (ptrdiff_t)(r + 0.5);
    rr -= rr % mr;                 /* floor to MR for panel alignment */
    if (rr < 0) rr = 0;
    if (rr > n) rr = n;
    return rr;
}

void etri_row_bounds(char uplo, ptrdiff_t n, ptrdiff_t nth, ptrdiff_t tid,
                     ptrdiff_t mr, ptrdiff_t *m_lo, ptrdiff_t *m_hi)
{
    ptrdiff_t lo = tri_boundary(uplo, n, nth, tid, mr);
    ptrdiff_t hi = tri_boundary(uplo, n, nth, tid + 1, mr);
    if (hi < lo) hi = lo;
    *m_lo = lo;
    *m_hi = hi;
}
