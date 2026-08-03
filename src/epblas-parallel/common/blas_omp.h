/* blas_omp.h — shared OpenMP runtime helpers for the parallel BLAS overlay.
 *
 * Returns omp_get_max_threads() directly (no caching) so callers always
 * observe the current `nthreads-var` ICV, including changes from
 * omp_set_num_threads() between calls.
 *
 * A previous version cached the first call's result to avoid a libgomp
 * ICV lookup on every dispatch. That cache locked itself to the first
 * caller's omp_set_num_threads() value — fine in production where
 * OMP_NUM_THREADS is set once at startup, but it silently disabled
 * parallelism in perf benches that alternate omp_set_num_threads(1)
 * and omp_set_num_threads(N). At libquadmath rate the ICV-lookup cost
 * is well below the per-call BLAS overhead, so the cache wasn't pulling
 * its weight anyway.
 */
#ifndef EPBLAS_PARALLEL_BLAS_OMP_H
#define EPBLAS_PARALLEL_BLAS_OMP_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Thread counts/ids are ptrdiff_t internally; the raw int from the OpenMP
 * runtime is widened here, at the boundary wrapper, so no caller handles int.
 * (This and the public Fortran facade are the only two places int is allowed.) */
#ifdef _OPENMP
#include <omp.h>
static inline ptrdiff_t blas_omp_max_threads(void) {
    int v = omp_get_max_threads();
    return (v < 1) ? 1 : v;
}
#else
static inline ptrdiff_t blas_omp_max_threads(void) { return 1; }
#endif

/* The other two runtime queries, wrapped for the same reason. `blas_omp_max_threads`
 * had a wrapper from the start and these did not, so hundreds of call sites
 * open-coded `ptrdiff_t tid = omp_get_thread_num();` and did their own widening —
 * the exact thing the invariant above forbids, and invisible to the old
 * check_int_boundary.py, which scanned for bare-`int` declarations and saw a
 * correct-looking ptrdiff_t one. That guard now also bans the raw omp_get_*()
 * calls outside this file, so the gap cannot reopen.
 *
 * The distinction the names make is the load-bearing part. `blas_omp_max_threads()`
 * is what the runtime *could* give you; `blas_omp_num_threads()` is the size of the
 * team you are *actually in*. A partition must divide by the second and index by
 * `blas_omp_thread_num()`, or the tail of the range goes uncomputed when the two
 * differ (OMP_DYNAMIC=TRUE, OMP_THREAD_LIMIT, pool pressure). That defect was live
 * in 16 kind10 sites until it was fixed alongside these wrappers; pair them with
 * blas_part_bound() below and it cannot be spelled wrongly.
 *
 * Outside a parallel region both return 1, which is what the serial fallbacks want. */
#ifdef _OPENMP
static inline ptrdiff_t blas_omp_thread_num(void) {
    int v = omp_get_thread_num();
    return (v < 0) ? 0 : v;
}
static inline ptrdiff_t blas_omp_num_threads(void) {
    int v = omp_get_num_threads();
    return (v < 1) ? 1 : v;
}
#else
static inline ptrdiff_t blas_omp_thread_num(void) { return 0; }
static inline ptrdiff_t blas_omp_num_threads(void) { return 1; }
#endif

/* Whether threading is worth attempting at all: more than one thread is
 * available. The canonical spelling of the `blas_omp_max_threads() > 1` capability
 * check that gates every threaded dispatch — wrap it once so the "can we thread"
 * policy lives in one place. Most dispatches want blas_omp_should_thread()
 * (below), which also rules out re-entrant calls; use this bare form only where
 * the !omp_in_parallel() half is handled separately. */
static inline bool blas_omp_available(void) { return blas_omp_max_threads() > 1; }

/* Should THIS dispatch spin up its own team? True iff the runtime can give us
 * more than one thread AND we are not already inside a parallel region — a
 * re-entrant call from another routine's region must run serially (the overlay's
 * flat regions don't nest). This is the canonical "can+should we thread"
 * decision; the per-routine size threshold stays at the call site (every
 * routine's break-even differs), so a dispatch pairs it with its own work test:
 *     const bool use_omp = (n >= FOO_OMP_MIN && blas_omp_should_thread());
 * and an early-return serial fallback reads:
 *     if (n <= FOO_OMP_MIN || !blas_omp_should_thread()) return serial(...);
 * Defined in both build modes (false, constant-folded, without _OPENMP) so the
 * call site needs no `#ifdef _OPENMP` around the decision; being `static inline`
 * its codegen is identical to the open-coded predicate it replaces. */
#ifdef _OPENMP
static inline bool blas_omp_should_thread(void) {
    return blas_omp_max_threads() > 1 && !omp_in_parallel();
}
#else
static inline bool blas_omp_should_thread(void) { return false; }
#endif

/* Balanced 1-D partition bound: the low index of chunk `idx` of `nparts` over
 * [0, total). Front-loaded-remainder scheme — every chunk gets base = total/nparts
 * elements and the first rem = total%nparts chunks get one extra, so chunk sizes
 * differ by at most one and the heavier chunks are threads 0..rem-1:
 *     lo(idx) = idx*base + min(idx, rem).
 * Overflow-safe in pure 64-bit with no wide type or libgcc soft-division: idx*base
 * <= nparts*base <= total always, so the product cannot exceed ptrdiff_t (the
 * `(long long)total*idx` floor idiom this replaced WAS a real ILP64 overflow once
 * total > ~2^63/nparts). total >= 0, 0 <= idx <= nparts, nparts >= 1; result is in
 * [0,total]. Computed once per thread per dispatch, never per element. This is the
 * single partition primitive — every unit-granularity range split routes here so
 * the scheme (and its overflow guard) lives in one place. */
static inline ptrdiff_t blas_part_bound(ptrdiff_t total, ptrdiff_t idx,
                                        ptrdiff_t nparts) {
    const ptrdiff_t base = total / nparts;
    const ptrdiff_t rem  = total % nparts;
    return idx * base + (idx < rem ? idx : rem);
}

/* Outer panel width for a threaded L3 panel loop. The cache-tuned serial
 * block `nb` leaves too few panels to feed the team at small problem sizes
 * (axis=64, nb=32 -> 2 panels, so 2 of 4 threads sit idle), and just above
 * each multiple of nt*ppt panels it strands a near-empty final round (e.g.
 * 13 nb-panels over 12 slots: one thread does 2 panels while 11 wait).
 * Round the panel COUNT up to a whole number of team rounds instead: with
 *     rounds = ceil(axis / (nb*nt*ppt))
 * the width  pw = ceil(axis / (rounds*nt*ppt))  is the widest step that
 * still divides the loop into rounds*nt*ppt near-equal panels, so every
 * round is full and no panel exceeds nb. When nb already feeds the team
 * exactly (axis a multiple of nb*nt*ppt) this returns nb unchanged, and pw
 * only ever shrinks below nb by the minimum needed to level the rounds —
 * large N keeps cache-sized panels. No lower floor: a panel narrower than
 * the old floor of 8 only occurs when axis itself is tiny, where a short
 * panel beats an idle thread. Use ppt=1 for equal-work (rectangular) panels
 * balanced by schedule(static); a larger ppt for triangular work that needs
 * finer granularity for dynamic balance. */
static inline ptrdiff_t blas_omp_panel_width(ptrdiff_t axis, ptrdiff_t nt,
                                             ptrdiff_t nb, ptrdiff_t ppt) {
    if (nt <= 1 || axis <= 0) return nb;
    const ptrdiff_t slots = nt * ppt;
    ptrdiff_t rounds = (axis + nb * slots - 1) / (nb * slots);
    if (rounds < 1) rounds = 1;
    ptrdiff_t pw = (axis + rounds * slots - 1) / (rounds * slots);
    if (pw < 1)  pw = 1;
    if (pw > nb) pw = nb;
    return pw;
}

#ifdef __cplusplus
}
#endif

#endif /* EPBLAS_PARALLEL_BLAS_OMP_H */
