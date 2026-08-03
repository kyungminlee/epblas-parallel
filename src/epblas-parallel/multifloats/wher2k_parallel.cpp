/*
 * wher2k_ — multifloats complex (DD) Hermitian rank-2k update, public Fortran
 * entry. THREADING ORCHESTRATION ONLY: all the math lives in wher2k_serial.cpp
 * (SIMD + scalar diagonal kernels, block policy, the per-block worker, the
 * per-column triangle scaler and the diagonal-imaginary zeroer), shared
 * through wher2k_kernel.h.
 *
 *   C := alpha · A · Bᴴ + conj(alpha) · B · Aᴴ + beta · C  (TRANS='N')
 *   C := alpha · Aᴴ · B + conj(alpha) · Bᴴ · A + beta · C  (TRANS='C')
 *   alpha complex, beta real, A/B/C complex, the diagonal of C stays real.
 *
 * One `omp parallel for` over the jc BLOCK loop (schedule(dynamic,1)). Each
 * diagonal block owns a disjoint set of C columns, so its diagonal update and
 * two trailing gemm calls write disjoint regions — race-free and bitwise-
 * identical to the serial sweep. The alpha==0 / K==0 early exit either zeroes
 * the diagonal imaginary parts (beta==1, serial) or fans the per-column
 * triangle scale (schedule(static, 1)). Delegates to wher2k_serial when nested.
 */
#include "wher2k_kernel.h"
#include "mf_util.h"
#include "mf_pred.h"
#include "../common/epblas_facade.h"
#include <cstddef>
#include <cctype>
#ifdef _OPENMP
#include <omp.h>
#include "../common/blas_omp.h"
#endif

namespace mf = multifloats;
using TR = mf::float64x2;
using TC = mf::complex64x2;


/* zero/one predicates — see mf_pred.h */
using mf_pred::eq0;
using mf_pred::eq1;

using mf_util::up;  /* char flag uppercase — mf_util.h */

static void wher2k_core(
    char uplo, char trans,
    std::ptrdiff_t n, std::ptrdiff_t k,
    const TC *alpha_,
    const TC *a, std::ptrdiff_t lda,
    const TC *b, std::ptrdiff_t ldb,
    const TR *beta_,
    TC *c, std::ptrdiff_t ldc)
{
#ifdef _OPENMP
    if (omp_in_parallel()) {
        wher2k_serial(uplo, trans, n, k, alpha_, a, lda, b, ldb, beta_,
                      c, ldc);
        return;
    }
#endif
    const TC alpha = *alpha_;
    const TR beta  = *beta_;
    const char UPLO = up(&uplo);
    const char TRANS = up(&trans);
    (void)lda; (void)ldb;

    if (n == 0) return;

    if ((eq0(alpha.re) && eq0(alpha.im)) || k == 0) {
        if (eq1(beta)) {
            for (std::ptrdiff_t j = 0; j < n; ++j) wher2k_zero_diag_im(j, c, ldc);
            return;
        }
#ifdef _OPENMP
        const bool use_omp = (n >= WHER2K_OMP_MIN && blas_omp_available());
        #pragma omp parallel for if(use_omp) schedule(static, 1)
#endif
        for (std::ptrdiff_t j = 0; j < n; ++j) wher2k_scale_col(j, n, UPLO, beta, c, ldc);
        return;
    }

    const std::ptrdiff_t nb = wher2k_block_nb();

    std::ptrdiff_t pw = nb;
#ifdef _OPENMP
    const std::ptrdiff_t nthreads = blas_omp_max_threads();
    const bool use_omp = (n >= WHER2K_OMP_MIN && nthreads > 1);
    /* Shrink the block step so the team gets ~2·nthreads panels at small N
     * (N=64, nb=32 -> 2 blocks -> idle threads). Triangular C output makes the
     * per-block work uneven, so oversubscribe for dynamic balance -> ppt=2. */
    if (use_omp) pw = (std::ptrdiff_t)blas_omp_panel_width(n, nthreads, nb, 2);
    #pragma omp parallel for if(use_omp) schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t jc = 0; jc < n; jc += pw) {
        const std::ptrdiff_t jb = (n - jc < pw) ? (n - jc) : pw;
        wher2k_block(jc, jb, n, k, UPLO, TRANS, alpha, beta, a, lda, b, ldb, c, ldc);
    }
}

extern "C" {
EPBLAS_FACADE_SYR2K(wher2k, TC, TR, TC)
}
