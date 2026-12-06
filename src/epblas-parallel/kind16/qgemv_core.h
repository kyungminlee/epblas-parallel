/*
 * qgemv_core.h — prototype of qgemv_core, the by-value GEMV core that
 * qgemv.c defines with external linkage and qtrsv.c calls for its trailing
 * update. Both translation units include this header, so the definition is
 * checked against the one declaration the caller sees.
 *
 * Internal to the overlay.
 */
#ifndef EPBLAS_PARALLEL_KIND16_QGEMV_CORE_H
#define EPBLAS_PARALLEL_KIND16_QGEMV_CORE_H

#include <stddef.h>

void qgemv_core(
    char trans,
    ptrdiff_t m, ptrdiff_t n,
    const __float128 *alpha,
    const __float128 *restrict a, ptrdiff_t lda,
    const __float128 *restrict x, ptrdiff_t incx,
    const __float128 *beta,
    __float128 *restrict y, ptrdiff_t incy);

#endif /* EPBLAS_PARALLEL_KIND16_QGEMV_CORE_H */
