/* See CMakeLists.txt beside this file. Calls one routine per precision the
 * probe was linked against: escal_ (kind10), qscal_ (kind16) and, with
 * PROBE_MW, mscal_ (multifloats; a value is a (hi, lo) pair of doubles). */
#include <stdio.h>

extern void escal_(const int *n, const long double *alpha,
                   long double *x, const int *incx);
extern void qscal_(const int *n, const __float128 *alpha,
                   __float128 *x, const int *incx);
#ifdef PROBE_MW
extern void mscal_(const int *n, const double *alpha,
                   double *x, const int *incx);
#endif

int main(void)
{
    int n = 3, incx = 1;

    long double ealpha = 2.0L;
    long double e[3] = {1.0L, 2.0L, 3.0L};
    escal_(&n, &ealpha, e, &incx);
    if (e[0] != 2.0L || e[1] != 4.0L || e[2] != 6.0L) return 1;

    __float128 qalpha = 2;
    __float128 q[3] = {1, 2, 3};
    qscal_(&n, &qalpha, q, &incx);
    if (q[0] != 2 || q[1] != 4 || q[2] != 6) return 1;

#ifdef PROBE_MW
    double malpha[2] = {2.0, 0.0};
    double m[6] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0};
    mscal_(&n, malpha, m, &incx);
    if (m[0] != 2.0 || m[2] != 4.0 || m[4] != 6.0) return 1;
    puts("probe: escal, qscal, mscal ok");
#else
    puts("probe: escal, qscal ok (no mw)");
#endif
    return 0;
}
