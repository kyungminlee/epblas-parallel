/* Minimal downstream consumer of the kind10 (long double) and multifloats
 * (double-double) overlays.
 *
 * Calls the Fortran-ABI entry points escal_ and mscal_ (X := alpha * X), then
 * prints the linked library version. Build it with the CMakeLists.txt beside
 * this file against an installed epblas-parallel; see doc/user/usage.md.
 *
 * mscal_ is here to show that the mw overlay needs nothing from the consumer
 * that ey does not: this file is C, this project enables only C, and the C
 * linker driver resolves the overlay's own C++ runtime because the package
 * names it. */
#include <stdio.h>
#include <epblas-parallel/version.h>

/* Fortran-ABI BLAS scal: every argument is passed by reference, integers are
 * default (32-bit) INTEGER. The overlay supplies escal_ for REAL(KIND=10). */
extern void escal_(const int *n, const long double *alpha,
                   long double *x, const int *incx);

/* The same for double-double. One element is two doubles (hi, lo), so the
 * buffer below holds N elements in 2*N doubles and alpha is itself a pair.
 * (mscal_ is the real variant; wscal_ is complex, four doubles per element.) */
extern void mscal_(const int *n, const double *alpha,
                   double *x, const int *incx);

int main(void)
{
    enum { N = 5 };
    long double x[N] = {1.0L, 2.0L, 3.0L, 4.0L, 5.0L};
    long double alpha = 2.0L;
    int n = N, incx = 1;

    double m[2 * N] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0};
    double malpha[2] = {2.0, 0.0};

    escal_(&n, &alpha, x, &incx);
    mscal_(&n, malpha, m, &incx);

    printf("epblas-parallel %s — escal(alpha=2) result:\n",
           EPBLAS_PARALLEL_VERSION_STRING);
    for (int i = 0; i < N; ++i)
        printf("  x[%d] = %.1Lf\n", i, x[i]);

    printf("mscal(alpha=2) result (high parts):\n");
    for (int i = 0; i < N; ++i)
        printf("  m[%d] = %.1f\n", i, m[2 * i]);

    /* Doubling a small integer is exact in both formats, so the results are
     * compared for equality and a wrong one fails the run. */
    for (int i = 0; i < N; ++i)
        if (x[i] != 2.0L * (i + 1) || m[2 * i] != 2.0 * (i + 1)) return 1;
    return 0;
}
