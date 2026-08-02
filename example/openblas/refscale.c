/* Consumer of the OpenBLAS-derived reference archives (the A/B baseline the
 * overlays are measured against), not of the production overlays.
 *
 * Same Fortran-ABI entry points as the overlays — escal_ / mscal_, X := alpha*X
 * — because that is the point of the reference: the two packages are drop-in
 * for each other, so a benchmark can swap epblas-parallel:: for
 * epblas-openblas:: and change nothing else. Nothing here links
 * epblas-parallel; the two provide the same symbols and cannot share a link
 * line.
 *
 * mscal_ is the mw (double-double) one, so a buffer of N elements is 2*N
 * doubles (hi, lo) and alpha is itself a pair. Only the high parts are printed.
 *
 * epblas-openblas installs no version header — unlike epblas-parallel it is a
 * bare set of archives — so the version this was built against is checked at
 * configure time by the find_package() version request in the CMakeLists.txt
 * beside this file, not at runtime here.
 */
#include <stdio.h>

extern void escal_(const int *n, const long double *alpha,
                   long double *x, const int *incx);

extern void mscal_(const int *n, const double *alpha,
                   double *x, const int *incx);

int main(void)
{
    int n = 3, incx = 1;

    long double ealpha = 2.0L;
    long double e[3] = {1.0L, 2.0L, 3.0L};

    double malpha[2] = {2.0, 0.0};
    double m[6] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0};

    escal_(&n, &ealpha, e, &incx);
    mscal_(&n, malpha, m, &incx);

    printf("epblas-openblas reference — escal(alpha=2): %.1Lf %.1Lf %.1Lf\n",
           e[0], e[1], e[2]);
    printf("epblas-openblas reference — mscal(alpha=2): %.1f %.1f %.1f\n",
           m[0], m[2], m[4]);

    if (e[0] != 2.0L || e[1] != 4.0L || e[2] != 6.0L) return 1;
    if (m[0] != 2.0 || m[2] != 4.0 || m[4] != 6.0) return 1;
    return 0;
}
