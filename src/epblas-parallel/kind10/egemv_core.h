/*
 * egemv_core.h — prototype of egemv_core, the by-value GEMV core that
 * egemv.c defines with external linkage and etrsv.c calls for its trailing
 * update. Both translation units include this header, so the definition is
 * checked against the one declaration the caller sees.
 *
 * Internal to the overlay.
 */
#ifndef EPBLAS_PARALLEL_KIND10_EGEMV_CORE_H
#define EPBLAS_PARALLEL_KIND10_EGEMV_CORE_H

#include <stddef.h>

void egemv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    const long double *alpha,
    const long double *restrict a, ptrdiff_t lda,
    const long double *restrict x, ptrdiff_t incx,
    const long double *beta,
    long double *restrict y, ptrdiff_t incy);

#endif /* EPBLAS_PARALLEL_KIND10_EGEMV_CORE_H */
