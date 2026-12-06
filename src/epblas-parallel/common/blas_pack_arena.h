/* blas_pack_arena.h — the persistent grow-only thread-local pack arena.
 *
 * Every blocked L3 kernel needs Ap/Bp pack scratch sized from the current
 * call's blocking. Most of them get it the same way (the kind16 gemm/symm/hemm
 * kernels still allocate per call), and the reason is worth stating once rather
 * than in each of them.
 *
 * A per-call aligned_alloc+free of these 256KB-2MB buffers is NOT free: both
 * exceed glibc's mmap threshold, and freeing them raises the arena's *trim*
 * threshold only to ~2x block, so freeing both Ap+Bp each call trips
 * malloc_trim -> the arena is handed back to the OS and re-grown next call,
 * re-faulting every touched page. Measured 96 minor faults/call at N=128
 * (perf: 1.9M faults over 20k calls) vs ~0 for the openblas reference, which
 * allocates UNBOUNDED (larger) buffers whose bigger trim threshold keeps the
 * arena resident — a ~3% wall gap at N<=128 that is pure page-fault kernel
 * time, not compute. Keeping one grow-only buffer per thread (never freed, not
 * even at thread exit) sidesteps the heuristic entirely and matches what a
 * real HPC library's per-thread memory pool does.
 *
 * The arena storage stays at the call site as a `static __thread` pair, not
 * here: which thread owns an arena is part of each kernel's threading design,
 * and a shared arena would alias between a caller and a kernel it calls. What
 * lives here is only the grow rule they all agree on. A caller looks like
 *
 *     static __thread TR *g_pack = NULL;
 *     static __thread size_t g_pack_cap = 0;
 *     const size_t ap_al = (ap_bytes + 63) & ~(size_t)63;
 *     const size_t need  = ap_al + ((bp_bytes + 63) & ~(size_t)63);
 *     g_pack = blas_pack_arena_reserve(g_pack, &g_pack_cap, need);
 *     if (g_pack) { ... carve Ap at g_pack, Bp at g_pack + ap_al ... }
 *
 * and still owns the carve: how the block is divided (one Ap|Bp pair, two of
 * them, a shared Bp plus a per-thread Ap slot each) differs per kernel and is
 * documented there.
 */
#ifndef EPBLAS_PARALLEL_BLAS_PACK_ARENA_H
#define EPBLAS_PARALLEL_BLAS_PACK_ARENA_H

#include <stddef.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Ensure `*cap` >= `need`, reallocating only on growth; returns the arena
 * (unchanged when it already fits) or NULL if the allocation failed.
 *
 * Grow-only and never shrinks, so a run settles at its high-water mark after a
 * few calls and the steady state costs one compare. On failure `*cap` is reset
 * to 0 rather than left describing a freed block — the caller's `if (arena)`
 * then takes its out-of-memory path, and the next call retries from scratch.
 *
 * Takes and returns void* rather than writing through a T** out-param: the
 * callers hold `TR *` / `T *`, and aliasing those through `void **` is the kind
 * of thing that is fine until a compiler decides otherwise.
 */
static inline void *blas_pack_arena_reserve(void *arena, size_t *cap, size_t need)
{
    if (need <= *cap)
        return arena;
    free(arena);
    size_t grown = need + (need >> 1);      /* 1.5x headroom to amortize regrow */
    grown = (grown + 63) & ~(size_t)63;
    void *fresh = aligned_alloc(64, grown);
    *cap = fresh ? grown : 0;
    return fresh;
}

#ifdef __cplusplus
}
#endif

#endif /* EPBLAS_PARALLEL_BLAS_PACK_ARENA_H */
