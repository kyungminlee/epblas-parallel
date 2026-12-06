/* blas_alloc.h — the one place this library asks the heap for scratch.
 *
 * Policy: an allocation failure ends the process. The BLAS interface has no
 * way to report one, and every alternative a kernel can improvise is worse: a
 * silent return leaves the output half-updated (C scaled by beta and not
 * accumulated into), and a per-thread "did my buffer arrive" branch inside a
 * parallel region skips worksharing constructs the rest of the team is
 * waiting in. OpenBLAS and BLIS terminate here too.
 *
 * So these never return NULL, and a caller must not test for it. That is what
 * makes the placement of an allocation irrelevant to correctness: before or
 * after the beta pass, inside or outside a parallel region, the kernel either
 * has its buffer or the process is gone.
 *
 * The interface is an acquire/release pair rather than malloc/free on
 * purpose. Today acquire is a fresh block and release frees
 * it; a retained per-thread pool can replace both here without touching a
 * call site. (The Level-3 pack buffers already are retained — see
 * blas_pack_arena.h, which grows through blas_scratch_acquire.)
 *
 * Raw malloc/calloc/aligned_alloc/free elsewhere under src/epblas-parallel is
 * rejected by test/check_raw_alloc.py.
 */
#ifndef EPBLAS_PARALLEL_BLAS_ALLOC_H
#define EPBLAS_PARALLEL_BLAS_ALLOC_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__)
__attribute__((noreturn, cold, unused))
#endif
static void blas_scratch_fail(size_t bytes)
{
    fprintf(stderr, "epblas-parallel: scratch allocation of %zu bytes failed\n",
            bytes);
    abort();
}

/* `bytes` of uninitialized scratch, 64-byte aligned. Never returns NULL.
 * A zero request yields a valid, releasable block. */
static inline void *blas_scratch_acquire(size_t bytes)
{
    if (bytes > SIZE_MAX - 63)
        blas_scratch_fail(bytes);
    size_t rounded = (bytes + 63) & ~(size_t)63;
    if (rounded == 0)
        rounded = 64;
    void *p = aligned_alloc(64, rounded);
    if (!p)
        blas_scratch_fail(bytes);
    return p;
}

/* `count * size` bytes of zeroed scratch. Never returns NULL; an overflowing
 * product is an allocation failure. This is calloc underneath, not acquire +
 * memset: for the large per-thread accumulators it serves, calloc gets pages
 * the kernel already zeroed and a memset would touch every one of them. The
 * price is alignment — only what calloc guarantees, not 64 bytes. */
static inline void *blas_scratch_acquire_zeroed(size_t count, size_t size)
{
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p)
        blas_scratch_fail(size != 0 && count > SIZE_MAX / size
                              ? SIZE_MAX : count * size);
    return p;
}

/* Hand back a block from either acquire. NULL is accepted and ignored. */
static inline void blas_scratch_release(void *p)
{
    free(p);
}

#ifdef __cplusplus
}
#endif

#endif /* EPBLAS_PARALLEL_BLAS_ALLOC_H */
