/* Hand-maintained perf harness (originally generated; the generator was retired).
 *
 * Kernel-isolated C perf harness for qcabs1 (overlay vs migrated).
 * Built per-executable with -ffunction-sections / --gc-sections.
 */
#include "../perf_common.h"

#include <quadmath.h>
#ifdef __cplusplus
#define BLAS_EXTERN extern "C"
#else
#define BLAS_EXTERN extern
#endif
typedef __float128 Q16;
typedef _Complex float __attribute__((mode(TC))) X16;
#define Q16_FROM(d) ((Q16)(double)(d))
#define X16_FROM(re, im) ((X16)((Q16)(double)(re) + 1.0i * (Q16)(double)(im)))
static inline Q16 Tr_from_d(double d) { return (Q16)d; }
static inline X16 Tc_from_d(double d) { return (X16)((Q16)d); }


BLAS_EXTERN Q16 qcabs1_(const X16 *);
BLAS_EXTERN Q16 qcabs1_migrated_(const X16 *);

static void run_one(int iters, int warmup) {
    X16 Z = X16_FROM(0.7, 0.0);
    Q16 acc = Tr_from_d(0.0);
    for (int r = 0; r < warmup; ++r) {
        acc += qcabs1_(&Z);
        acc += qcabs1_migrated_(&Z);
    }
    double t_subject, t_mg;
    PERF_TIME(t_subject, iters, acc += qcabs1_(&Z));
    PERF_TIME(t_mg,      iters, acc += qcabs1_migrated_(&Z));
    /* per-call proxy: 2 abs + 1 add */
    PERF_EMIT("qcabs1", "-", iters, iters, t_subject, t_mg);
    if ((double)(*((double*)&acc)) == -123e30) return;
}

int main(void) {
    int iters  = perf_env_int("BLAS_PERF_ITERS", 100000);
    int warmup = perf_env_int("BLAS_PERF_WARMUP", 1000);
    perf_print_header();
    run_one(iters, warmup);
    return 0;
}
