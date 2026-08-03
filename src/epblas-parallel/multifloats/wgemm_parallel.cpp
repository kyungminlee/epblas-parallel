/*
 * wgemm_ — multifloats complex GEMM (complex64x2, complex double-double),
 * public Fortran entry. THREADING ORCHESTRATION ONLY: all the math lives in
 * wgemm_serial.cpp (scalar + SIMD complex packers and micro-kernels, block
 * policy), shared through wgemm_kernel.h.
 *
 *   C := alpha * op(A) * op(B) + beta * C
 *
 * Two regimes (mirrors mgemm_parallel.cpp):
 *   - blas_omp_should_thread() false — either called from inside another
 *     OpenMP team (the L3 family running wgemm trailing updates inside their
 *     own `omp parallel`) or the runtime has a single thread: open NO region,
 *     run the single-thread kernel in the calling thread.
 *   - Called at top level with threads available: fan the ic loop (M axis)
 *     across the team, with MC capped so the block count tracks the team
 *     size. The four SoA Bp arrays are shared and packed cooperatively over
 *     their disjoint panels; each thread keeps a private Ap in a persistent
 *     pack arena. Threading the N axis with the fixed NC = 256 offered only
 *     ceil(N/256) work units regardless of core count, and per-call
 *     aligned_alloc/free of pack scratch inside the region made idle threads
 *     a net cost. Results stay bit-identical to the serial core (the
 *     partition axis and MC change which rows land in which kernel tile,
 *     never the per-element accumulation order over p).
 *
 * Fortran ABI: name lowercased + trailing underscore; scalars by pointer;
 * character args followed by hidden trailing size_t lengths; COMPLEX64x2 ↔
 * the POD `complex64x2` (two float64x2), matching gfortran's
 * `type(complex64x2)`.
 */

#include "wgemm_kernel.h"
#include "mf_dispatch.h"   /* mf_have_avx2_fma() runtime gate */
#include "mf_pred.h"
#include "../common/blas_char.h"
#ifdef _OPENMP
#include <omp.h>   /* before blas_omp.h: C++ must not first see omp.h inside
                    * that header's extern "C" block (templates in omp.h) */
#endif
#include "../common/blas_omp.h"
#include "../common/blas_math.h"
#include "../common/blas_pack_arena.h"
#include "../common/epblas_facade.h"
#include <cstddef>

namespace mf = multifloats;
using TC = mf::complex64x2;

namespace {
using mf_pred::ceq0;
}  // namespace

static void wgemm_core(
    char transa, char transb,
    std::ptrdiff_t m, std::ptrdiff_t n, std::ptrdiff_t k,
    const TC *alpha_,
    const TC *a, std::ptrdiff_t lda,
    const TC *b, std::ptrdiff_t ldb,
    const TC *beta_,
    TC *c, std::ptrdiff_t ldc)
{
    /* Re-entrant (inside another team) or single-thread runtime → the serial
     * core, in this thread, no region. One predicate covers both. */
    if (!blas_omp_should_thread()) {
        wgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
        return;
    }

    const TC alpha = *alpha_, beta = *beta_;
    const char ta = blas_trans_complex(transa);
    const char tb = blas_trans_complex(transb);

    if (m <= 0 || n <= 0) return;

    if (ceq0(alpha) || k == 0) {
        wgemm_beta_prepass(m, n, beta, c, ldc);
        return;
    }

    std::ptrdiff_t MC, KC, NC;
    wgemm_choose_blocks(&MC, &KC, &NC);

    /* Team-balanced MC cap — same derivation as mgemm_parallel.cpp: `rounds`
     * is how many blocks per thread the cache-tuned MC would give, and the
     * cap re-splits M evenly over rounds*nthr blocks so no thread receives an
     * extra block under schedule(static). Round the cap UP to a multiple of
     * MR; shrink-only. */
#ifdef MBLAS_SIMD_DD
    /* Runtime AVX2/FMA dispatch is process-constant, so hoist it: the team
     * agrees on the branch, and the shared Bp is sized before the region. */
    const bool use_simd = mf_have_avx2_fma();
    const std::ptrdiff_t MR = use_simd ? wgemm_simd_MR() : 1;
#else
    const std::ptrdiff_t MR = 1;
#endif
    const std::ptrdiff_t nthr = blas_omp_max_threads();
    const std::ptrdiff_t rounds = (m + MC * nthr - 1) / (MC * nthr);
    std::ptrdiff_t cap =
        blas_round_up((m + rounds * nthr - 1) / (rounds * nthr), MR);
    if (cap < MR) cap = MR;
    if (MC > cap) MC = cap;

    /* Shared Bp, carved from the CALLING thread's persistent grow-only arena
     * (see blas_pack_arena.h). SIMD SoA layout is FOUR equal segments —
     * re_hi / re_lo / im_hi / im_lo at offsets 0..3 × bp_quarter; the scalar
     * path uses one TC block. */
    std::size_t bp_need;
    std::size_t bp_quarter = 0;
#ifdef MBLAS_SIMD_DD
    if (use_simd) {
        const std::ptrdiff_t W = wgemm_simd_pack_W();
        const std::ptrdiff_t NC_pad = blas_round_up(NC, W);
        bp_quarter = (static_cast<std::size_t>(KC) * NC_pad * sizeof(double) + 63)
                     & ~static_cast<std::size_t>(63);
        bp_need = 4 * bp_quarter;
    } else
#endif
    {
        bp_need = (static_cast<std::size_t>(KC) * NC * sizeof(TC) + 63)
                  & ~static_cast<std::size_t>(63);
    }
    static __thread void *g_bpack = nullptr;
    static __thread std::size_t g_bpack_cap = 0;
    g_bpack = blas_pack_arena_reserve(g_bpack, &g_bpack_cap, bp_need);
    /* Capture into an ordinary local: g_bpack is thread-local, and inside the
     * region each WORKER would read its own (null) copy instead of the calling
     * thread's arena. `bpack` is firstprivate'd into the team as a plain
     * pointer value, so every thread shares the one buffer. */
    void *const bpack = g_bpack;
    if (!bpack) {
        wgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
        return;
    }

    /* All-or-none packing-buffer guard (see mgemm_parallel.cpp): any thread
     * whose private Ap arena failed sets the shared flag, a barrier makes the
     * decision uniform BEFORE the first worksharing construct, and on failure
     * every thread skips the whole guarded block — including the beta
     * pre-pass, so the fallback below must see the ORIGINAL beta. */
    bool alloc_failed = false;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        /* Private Ap from this worker's own persistent arena (hot-team reuse
         * keeps workers — and their arenas — alive across calls). */
        static __thread TC *g_apack = nullptr;
        static __thread std::size_t g_apack_cap = 0;
        const std::size_t ap_need =
            (static_cast<std::size_t>(MC) * KC * sizeof(TC) + 63)
            & ~static_cast<std::size_t>(63);
        g_apack = static_cast<TC *>(
            blas_pack_arena_reserve(g_apack, &g_apack_cap, ap_need));
        TC *Ap = g_apack;
        if (!Ap) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            alloc_failed = true;
        }
#ifdef _OPENMP
        #pragma omp barrier
#endif
        if (!alloc_failed) {
            /* beta pre-pass, spread over the team by column; the implicit
             * barrier at the end keeps every C column scaled before any
             * kernel writes into it. */
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (std::ptrdiff_t j = 0; j < n; ++j)
                wgemm_beta_prepass_range(m, beta, c, ldc, j, j + 1);

#ifdef MBLAS_SIMD_DD
            if (use_simd) {
            double *Bp_rh = static_cast<double *>(bpack);
            double *Bp_rl = reinterpret_cast<double *>(
                static_cast<unsigned char *>(bpack) + bp_quarter);
            double *Bp_ih = reinterpret_cast<double *>(
                static_cast<unsigned char *>(bpack) + 2 * bp_quarter);
            double *Bp_il = reinterpret_cast<double *>(
                static_cast<unsigned char *>(bpack) + 3 * bp_quarter);
            const std::ptrdiff_t W = wgemm_simd_pack_W();
            for (std::ptrdiff_t jc = 0; jc < n; jc += NC) {
                const std::ptrdiff_t jb = (n - jc < NC) ? (n - jc) : NC;
                for (std::ptrdiff_t pc = 0; pc < k; pc += KC) {
                    const std::ptrdiff_t pb = (k - pc < KC) ? (k - pc) : KC;
                    /* Cooperative pack of the shared SoA Bp: `omp for` over
                     * its W-wide panels, each a disjoint region of all four
                     * arrays. The implicit barrier makes the fully packed Bp
                     * safe below. */
                    const std::ptrdiff_t npanels = (jb + W - 1) / W;
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t q = 0; q < npanels; ++q)
                        wgemm_pack_B_soa_complex_range(b, ldb, pc, jc, pb, jb, tb,
                                                       Bp_rh, Bp_rl, Bp_ih, Bp_il,
                                                       q, q + 1);
                    /* THE parallel axis: ic (M), block count ceil(m/MC) with
                     * MC capped by the team size above. */
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ic = 0; ic < m; ic += MC) {
                        const std::ptrdiff_t ib = (m - ic < MC) ? (m - ic) : MC;
                        wgemm_pack_A(a, lda, ic, pc, ib, pb, ta, Ap);
                        wgemm_inner_kernel_simd_complex(ib, jb, pb, alpha, Ap,
                                                        Bp_rh, Bp_rl, Bp_ih, Bp_il,
                                                        &c[static_cast<std::size_t>(jc) * ldc + ic],
                                                        ldc);
                    }
                    /* implicit barrier at end of `for` keeps Bp stable for
                     * the next (jc, pc) iteration. */
                }
            }
            } else
#endif
            {
            TC *Bp = static_cast<TC *>(bpack);
            for (std::ptrdiff_t jc = 0; jc < n; jc += NC) {
                const std::ptrdiff_t jb = (n - jc < NC) ? (n - jc) : NC;
                for (std::ptrdiff_t pc = 0; pc < k; pc += KC) {
                    const std::ptrdiff_t pb = (k - pc < KC) ? (k - pc) : KC;
                    /* Cooperative pack of the shared Bp by column — the
                     * scalar Bp's disjoint unit (see wgemm_pack_B_range). */
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t q = 0; q < jb; ++q)
                        wgemm_pack_B_range(b, ldb, pc, jc, pb, jb, tb, Bp,
                                           q, q + 1);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ic = 0; ic < m; ic += MC) {
                        const std::ptrdiff_t ib = (m - ic < MC) ? (m - ic) : MC;
                        wgemm_pack_A(a, lda, ic, pc, ib, pb, ta, Ap);
                        wgemm_inner_kernel(ib, jb, pb, alpha, Ap, Bp,
                                           &c[static_cast<std::size_t>(jc) * ldc + ic],
                                           ldc);
                    }
                }
            }
            }
        }
    }

    if (alloc_failed) {
        /* Serial fallback with the ORIGINAL beta: the guarded block — beta
         * pre-pass included — never ran, so C is untouched. */
        wgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
    }
}

extern "C" {
EPBLAS_FACADE_GEMM(wgemm, TC)
}
