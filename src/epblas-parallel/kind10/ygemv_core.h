/*
 * ygemv_core.h — prototype of ygemv_core, the by-value GEMV core that
 * ygemv.c defines with external linkage and ytrsv.c calls for its trailing
 * update. Both translation units include this header, so the definition is
 * checked against the one declaration the caller sees.
 *
 * Internal to the overlay.
 */
#ifndef EPBLAS_PARALLEL_KIND10_YGEMV_CORE_H
#define EPBLAS_PARALLEL_KIND10_YGEMV_CORE_H

#include <stddef.h>

void ygemv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    const _Complex long double *alpha,
    const _Complex long double *restrict a, ptrdiff_t lda,
    const _Complex long double *restrict x, ptrdiff_t incx,
    const _Complex long double *beta,
    _Complex long double *restrict y, ptrdiff_t incy);

#endif /* EPBLAS_PARALLEL_KIND10_YGEMV_CORE_H */
