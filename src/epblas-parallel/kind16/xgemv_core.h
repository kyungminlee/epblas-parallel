/*
 * xgemv_core.h — prototype of xgemv_core, the by-value GEMV core that
 * xgemv.c defines with external linkage and xtrsv.c calls for its trailing
 * update. Both translation units include this header, so the definition is
 * checked against the one declaration the caller sees.
 *
 * Internal to the overlay.
 */
#ifndef EPBLAS_PARALLEL_KIND16_XGEMV_CORE_H
#define EPBLAS_PARALLEL_KIND16_XGEMV_CORE_H

#include <stddef.h>
#include <quadmath.h>

void xgemv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    const __complex128 *alpha,
    const __complex128 *restrict a, ptrdiff_t lda,
    const __complex128 *restrict x, ptrdiff_t incx,
    const __complex128 *beta,
    __complex128 *restrict y, ptrdiff_t incy);

#endif /* EPBLAS_PARALLEL_KIND16_XGEMV_CORE_H */
