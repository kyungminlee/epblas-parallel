/* Consumer of the multifloats (mw) overlay from a project with CXX enabled.
 *
 * The overlay is C++ underneath, so its targets ship in a second export set,
 * included only once the C++ dependencies resolve. Linking eyblas alongside it
 * keeps both export sets in one link line: if resolving the C++ half ever
 * regresses to failing the whole package again, this stops finding eyblas too.
 *
 * The source is C, not C++, and deliberately so: it is the same translation
 * unit a LANGUAGES C consumer would write. What CXX buys here is the link
 * step, and nothing in this file depends on it.
 *
 * mw is real double-double: one element is two doubles (hi, lo), so x[0], x[2],
 * x[4] are the high parts of the three elements. (wscal_ is the complex one --
 * four doubles per element -- and calling it on this buffer overruns it.)
 */
#include <stdio.h>
#include <epblas-parallel/version.h>

void mscal_(const int *n, const double *a, double *x, const int *incx);
void escal_(const int *n, const long double *a, long double *x, const int *incx);

int main(void)
{
    int n = 3, incx = 1;

    double a[2] = {2.0, 0.0};
    double x[6] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0};
    mscal_(&n, a, x, &incx);

    long double ea = 2.0L;
    long double ex[3] = {1.0L, 2.0L, 3.0L};
    escal_(&n, &ea, ex, &incx);

    printf("epblas-parallel %s\n", EPBLAS_PARALLEL_VERSION_STRING);
    printf("mw mscal: %.1f %.1f %.1f\n", x[0], x[2], x[4]);
    printf("ey escal: %.1Lf %.1Lf %.1Lf\n", ex[0], ex[1], ex[2]);

    if (x[0] != 2.0 || x[2] != 4.0 || x[4] != 6.0) return 1;
    if (ex[0] != 2.0L || ex[1] != 4.0L || ex[2] != 6.0L) return 1;
    return 0;
}
