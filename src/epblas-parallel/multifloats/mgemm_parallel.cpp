/*
 * mgemm_ — multifloats real GEMM (float64x2, double-double), public Fortran
 * entry. THREADING ORCHESTRATION ONLY: all the math lives in mgemm_serial.cpp
 * (scalar + SIMD packers and micro-kernels, block-size policy), shared
 * through mgemm_kernel.h.
 *
 *   C := alpha * op(A) * op(B) + beta * C
 *
 * Two regimes:
 *   - blas_omp_should_thread() false — either called from inside another
 *     OpenMP team (the L3 family — mtrsm, mtrmm, mgemmtr, msyrk, msymm,
 *     msyr2k, and the w* twins, run mgemm trailing updates inside their own
 *     `omp parallel`) or the runtime has a single thread: open NO region,
 *     run the single-thread kernel in the calling thread.
 *   - Called at top level with threads available: fan the ic loop (M axis)
 *     across the team, with MC capped so the block count tracks the team
 *     size. Bp is shared and packed cooperatively over its disjoint panels;
 *     each thread keeps a private Ap in a persistent pack arena. Threading
 *     the N axis with the fixed NC = 256 offered only ceil(N/256) work units
 *     regardless of core count — a hard scaling ceiling at 8 threads for
 *     N = 2048 — and per-call aligned_alloc/free of pack scratch inside the
 *     region made idle threads a net cost. Same structure as
 *     egemm_parallel.c; results stay bit-identical to the serial core (the
 *     partition axis and MC change which rows land in which kernel tile,
 *     never the per-element accumulation order over p).
 *
 * Fortran ABI: name lowercased + trailing underscore; scalars by pointer;
 * character args followed by hidden trailing size_t lengths; REAL64x2 ↔ the
 * POD `float64x2` (sizeof == 2*double), matching gfortran's `type(real64x2)`.
 */

#include "mgemm_kernel.h"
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
using TR = mf::float64x2;

namespace {
using mf_pred::zero_dd;   /* shared DD constants — mf_pred.h */
}  // namespace

static void mgemm_core(
    char transa, char transb,
    std::ptrdiff_t m, std::ptrdiff_t n, std::ptrdiff_t k,
    const TR *alpha_,
    const TR *a, std::ptrdiff_t lda,
    const TR *b, std::ptrdiff_t ldb,
    const TR *beta_,
    TR *c, std::ptrdiff_t ldc)
{
    /* Re-entrant (inside another team) or single-thread runtime → the serial
     * core, in this thread, no region. One predicate covers both. */
    if (!blas_omp_should_thread()) {
        mgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
        return;
    }

    const TR alpha = *alpha_, beta = *beta_;
    const char ta = blas_trans_real(transa);
    const char tb = blas_trans_real(transb);

    if (m <= 0 || n <= 0) return;

    if (alpha == zero_dd || k == 0) {
        mgemm_beta_prepass(m, n, beta, c, ldc);
        return;
    }

    std::ptrdiff_t MC, KC, NC;
    mgemm_choose_blocks(&MC, &KC, &NC);

    /* This entry partitions the ic loop across the team via `omp for`, so the
     * block count ceil(M/MC) sets both the parallelism AND the balance: under
     * schedule(static) the critical path is ceil(blocks/nthr) blocks, so any
     * remainder blocks round the path UP a whole block. Shrink MC just enough
     * that the block count is (about) a multiple of the team size: `rounds` is
     * how many blocks per thread the cache-tuned MC would give, and the cap
     * re-splits M evenly over rounds*nthr blocks. rounds == 1 is the plain
     * team-size cap (m = 512 on 56 threads); without the rounds factor,
     * m = 512 on 6 threads leaves MC at 64 -> 8 blocks -> two threads take 2
     * blocks each and the speedup pins at 4 no matter the team size. Round the
     * cap UP to a multiple of MR — cap >= m/(rounds*nthr) guarantees
     * ceil(m/cap) <= rounds*nthr, so no thread receives an extra block. The
     * cap only ever SHRINKS MC (rounds >= m/(MC*nthr), so the re-split is
     * never coarser than MC): growing it would trade cache blocking for
     * parallelism that already exists. Local to this threaded entry; the
     * shared mgemm_choose_blocks() policy (serial path, L3 routines) is
     * untouched. */
#ifdef MBLAS_SIMD_DD
    /* Runtime AVX2/FMA dispatch is process-constant, so hoist it: the team
     * agrees on the branch, and the shared Bp is sized before the region. */
    const bool use_simd = mf_have_avx2_fma();
    const std::ptrdiff_t MR = use_simd ? mgemm_simd_MR() : 1;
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
     * (see blas_pack_arena.h for why it outlives the call: per-call
     * aligned_alloc/free of these buffers trips malloc_trim and re-faults
     * every page — at 56 threads that was ~36 MB of churn per call, charged
     * even to threads that received zero iterations). SoA layout uses two
     * halves (hi at 0, lo at bp_half); the scalar path uses one TR block. */
    std::size_t bp_need;
    std::size_t bp_half = 0;
#ifdef MBLAS_SIMD_DD
    if (use_simd) {
        const std::ptrdiff_t W = mgemm_simd_pack_W();
        const std::ptrdiff_t NC_pad = blas_round_up(NC, W);
        bp_half = (static_cast<std::size_t>(KC) * NC_pad * sizeof(double) + 63)
                  & ~static_cast<std::size_t>(63);
        bp_need = 2 * bp_half;
    } else
#endif
    {
        bp_need = (static_cast<std::size_t>(KC) * NC * sizeof(TR) + 63)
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
        mgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
        return;
    }

    /* All-or-none packing-buffer guard. Per-thread Ap arenas can fail
     * independently; a thread that skipped the `omp for` while its teammates
     * entered it would violate OpenMP's all-or-none worksharing rule. Any
     * failed thread sets this shared flag, a barrier makes the decision
     * uniform BEFORE the first worksharing construct, and on failure every
     * thread skips the whole guarded block — including the beta pre-pass, so
     * the fallback below must see the ORIGINAL beta. */
    bool alloc_failed = false;

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        /* Private Ap from this worker's own persistent arena (hot-team reuse
         * keeps workers — and their arenas — alive across calls). */
        static __thread TR *g_apack = nullptr;
        static __thread std::size_t g_apack_cap = 0;
        const std::size_t ap_need =
            (static_cast<std::size_t>(MC) * KC * sizeof(TR) + 63)
            & ~static_cast<std::size_t>(63);
        g_apack = static_cast<TR *>(
            blas_pack_arena_reserve(g_apack, &g_apack_cap, ap_need));
        TR *Ap = g_apack;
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
                mgemm_beta_prepass_range(m, beta, c, ldc, j, j + 1);

#ifdef MBLAS_SIMD_DD
            if (use_simd) {
            double *Bp_hi = static_cast<double *>(bpack);
            double *Bp_lo = reinterpret_cast<double *>(
                static_cast<unsigned char *>(bpack) + bp_half);
            const std::ptrdiff_t W = mgemm_simd_pack_W();
            for (std::ptrdiff_t jc = 0; jc < n; jc += NC) {
                const std::ptrdiff_t jb = (n - jc < NC) ? (n - jc) : NC;
                for (std::ptrdiff_t pc = 0; pc < k; pc += KC) {
                    const std::ptrdiff_t pb = (k - pc < KC) ? (k - pc) : KC;
                    /* Cooperative pack of the shared SoA Bp: `omp for` over
                     * its W-wide panels, each a disjoint Bp_hi/Bp_lo region.
                     * A single-thread pack would be a serial fraction; a
                     * per-thread pack would be nthr-fold redundant work. The
                     * implicit barrier makes the fully packed Bp safe below. */
                    const std::ptrdiff_t npanels = (jb + W - 1) / W;
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t q = 0; q < npanels; ++q)
                        mgemm_pack_B_soa_range(b, ldb, pc, jc, pb, jb, tb,
                                               Bp_hi, Bp_lo, q, q + 1);
                    /* THE parallel axis: ic (M), block count ceil(m/MC) with
                     * MC capped by the team size above. */
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ic = 0; ic < m; ic += MC) {
                        const std::ptrdiff_t ib = (m - ic < MC) ? (m - ic) : MC;
                        mgemm_pack_A(a, lda, ic, pc, ib, pb, ta, Ap);
                        mgemm_inner_kernel_simd(ib, jb, pb, alpha, Ap, Bp_hi, Bp_lo,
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
            TR *Bp = static_cast<TR *>(bpack);
            for (std::ptrdiff_t jc = 0; jc < n; jc += NC) {
                const std::ptrdiff_t jb = (n - jc < NC) ? (n - jc) : NC;
                for (std::ptrdiff_t pc = 0; pc < k; pc += KC) {
                    const std::ptrdiff_t pb = (k - pc < KC) ? (k - pc) : KC;
                    /* Cooperative pack of the shared Bp by column — the
                     * scalar Bp's disjoint unit (see mgemm_pack_B_range). */
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t q = 0; q < jb; ++q)
                        mgemm_pack_B_range(b, ldb, pc, jc, pb, jb, tb, Bp,
                                           q, q + 1);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (std::ptrdiff_t ic = 0; ic < m; ic += MC) {
                        const std::ptrdiff_t ib = (m - ic < MC) ? (m - ic) : MC;
                        mgemm_pack_A(a, lda, ic, pc, ib, pb, ta, Ap);
                        mgemm_inner_kernel(ib, jb, pb, alpha, Ap, Bp,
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
         * pre-pass included — never ran, so C is untouched. (Contrast the
         * pre-rewrite driver, whose pre-pass ran before the region and whose
         * fallback therefore had to pass beta = 1.) */
        mgemm_serial(transa, transb, m, n, k, alpha_, a, lda,
                     b, ldb, beta_, c, ldc);
    }
}

extern "C" {
EPBLAS_FACADE_GEMM(mgemm, TR)
}
