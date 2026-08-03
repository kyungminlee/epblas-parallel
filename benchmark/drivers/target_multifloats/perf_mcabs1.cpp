/* Hand-maintained perf harness (originally generated; the generator was retired).
 *
 * Kernel-isolated C perf harness for mcabs1 (overlay vs migrated).
 * Built per-executable with -ffunction-sections / --gc-sections.
 */
#include "../perf_common.h"

#ifdef __cplusplus
#define BLAS_EXTERN extern "C"
#else
#define BLAS_EXTERN extern
#endif
typedef struct { double v[2]; } MFR;     /* float64x2 layout (POD) */
typedef struct { MFR r; MFR i; } MFC;    /* complex64x2 layout (POD) */
static inline MFR MFR_FROM(double d) { MFR x; x.v[0] = d; x.v[1] = 0.0; return x; }
static inline MFC MFC_FROM(double re, double im) {
    MFC z;
    z.r.v[0] = re; z.r.v[1] = 0.0;
    z.i.v[0] = im; z.i.v[1] = 0.0;
    return z;
}
static inline MFR Tr_from_d(double d) { return MFR_FROM(d); }
static inline MFC Tc_from_d(double d) { return MFC_FROM(d, 0.0); }


BLAS_EXTERN MFR mcabs1_(const MFC *);
BLAS_EXTERN MFR mcabs1_migrated_(const MFC *);

/* MFR is a POD struct, so the kind10/kind16 `acc += cabs1_(&Z)` sink does not
 * compile here — this is the one place the family port is not mechanical. Use
 * the same volatile-xor sink the other multifloats scalar-return drivers use
 * (perf_mdot, perf_masum): it keeps the call from being optimized away without
 * adding arithmetic the type does not have. */
static volatile unsigned long perf_sink = 0;

static inline void sink_T(const MFR *p) {
    /* extract first 8 bytes of T into volatile sink */
    unsigned long w;
    memcpy(&w, (const void *)p, sizeof(w));
    perf_sink ^= w;
}

static void run_one(int iters, int warmup) {
    MFC Z = MFC_FROM(0.7, 0.0);
    MFR r;
    for (int i = 0; i < warmup; ++i) {
        r = mcabs1_(&Z);          sink_T(&r);
        r = mcabs1_migrated_(&Z); sink_T(&r);
    }
    double t_subject, t_mg;
    PERF_TIME(t_subject, iters, r = mcabs1_(&Z);          sink_T(&r));
    PERF_TIME(t_mg,      iters, r = mcabs1_migrated_(&Z); sink_T(&r));
    /* per-call proxy: 2 abs + 1 add */
    PERF_EMIT("mcabs1", "-", iters, iters, t_subject, t_mg);
}

int main(void) {
    int iters  = perf_env_int("BLAS_PERF_ITERS", 100000);
    int warmup = perf_env_int("BLAS_PERF_WARMUP", 1000);
    perf_print_header();
    run_one(iters, warmup);
    return 0;
}
