/* nested_fork_harness.c — no kernel opens a parallel region from inside one.
 *
 * Every threaded kernel gates on blas_omp_should_thread(), whose
 * !omp_in_parallel() half keeps a call made from the caller's own parallel
 * region serial. A gate that forgets that half still computes the right
 * answer — it just forks a nested team per call, oversubscribing the machine
 * (or, with nesting disabled, paying a fork/join for a team of one). The fuzz
 * suite cannot see that, so this counts the forks instead.
 *
 * It is linked in front of an unmodified benchmark driver
 * (benchmark/drivers/target_<t>/perf_<routine>), which already calls its
 * routine across the option letters, strides and sizes worth timing:
 *
 *   -Wl,--wrap=main            this file's __wrap_main runs the driver's main
 *   -Wl,--wrap=GOMP_parallel…  every libgomp entry point that starts a team
 *                              passes through a counting wrapper
 *
 * The driver runs twice. At top level, to count what the routine forks when
 * it is allowed to; then from inside a two-thread parallel region, where the
 * count must be zero.
 *
 * The first run is what makes the second one mean something. A zero in the
 * nested run proves nothing if the wrappers are not intercepting (another
 * OpenMP runtime, a new libgomp entry point, link-time inlining) or if the
 * driver's sizes stopped crossing the routine's thread gate. So the top-level
 * count is checked against an expectation passed on the command line:
 *
 *   nested_<routine> threaded   the routine must fork at top level
 *   nested_<routine> serial     the routine must never fork
 *
 * and a routine that changes category fails until the list in
 * test/epblas-parallel/CMakeLists.txt is updated to say so.
 *
 * GNU-only by construction (libgomp's ABI, ld --wrap); the CMake side
 * registers it only there.
 */
#include <omp.h>
#include <stdio.h>
#include <string.h>

enum { PHASE_IGNORE, PHASE_TOP, PHASE_NESTED, PHASE_COUNT };
static int phase = PHASE_IGNORE;
static long forks[PHASE_COUNT];
static long forks_from_active_region;

/* `nt` is the team size the compiler asked for: 0 = runtime default, n = a
 * num_threads(n) clause, and 1 is what GCC passes for a false if() clause.
 * A request for one thread is a serialized region — no team, no fork — and is
 * how `#pragma omp parallel for if(use_omp)` correctly stays serial, so it is
 * not counted. */
static void count_fork(unsigned nt)
{
    if (nt == 1)
        return;
    #pragma omp atomic
    forks[phase]++;
    /* Belt and braces for the nested phase: judged by the runtime's own view
     * of the encountering thread rather than by this file's bookkeeping. */
    if (phase != PHASE_IGNORE && omp_in_parallel()) {
        #pragma omp atomic
        forks_from_active_region++;
    }
}

typedef void (*gomp_fn)(void *);

/* GOMP_parallel and friends: (fn, data, num_threads, flags). */
void __real_GOMP_parallel(gomp_fn, void *, unsigned, unsigned);
void __wrap_GOMP_parallel(gomp_fn fn, void *data, unsigned nt, unsigned flags)
{
    count_fork(nt);
    __real_GOMP_parallel(fn, data, nt, flags);
}

unsigned __real_GOMP_parallel_reductions(gomp_fn, void *, unsigned, unsigned);
unsigned __wrap_GOMP_parallel_reductions(gomp_fn fn, void *data, unsigned nt,
                                         unsigned flags)
{
    count_fork(nt);
    return __real_GOMP_parallel_reductions(fn, data, nt, flags);
}

/* Pre-GCC-4.9 spelling; the matching GOMP_parallel_end does not fork. */
void __real_GOMP_parallel_start(gomp_fn, void *, unsigned);
void __wrap_GOMP_parallel_start(gomp_fn fn, void *data, unsigned nt)
{
    count_fork(nt);
    __real_GOMP_parallel_start(fn, data, nt);
}

/* Combined parallel loops with a chunk argument. */
#define WRAP_LOOP_CHUNK(name)                                              \
    void __real_##name(gomp_fn, void *, unsigned, long, long, long, long,  \
                       unsigned);                                          \
    void __wrap_##name(gomp_fn fn, void *data, unsigned nt, long start,    \
                       long end, long incr, long chunk, unsigned flags)    \
    {                                                                      \
        count_fork(nt);                                                      \
        __real_##name(fn, data, nt, start, end, incr, chunk, flags);       \
    }
WRAP_LOOP_CHUNK(GOMP_parallel_loop_static)
WRAP_LOOP_CHUNK(GOMP_parallel_loop_dynamic)
WRAP_LOOP_CHUNK(GOMP_parallel_loop_guided)
WRAP_LOOP_CHUNK(GOMP_parallel_loop_nonmonotonic_dynamic)
WRAP_LOOP_CHUNK(GOMP_parallel_loop_nonmonotonic_guided)

/* Combined parallel loops scheduled at run time: no chunk argument. */
#define WRAP_LOOP_RUNTIME(name)                                            \
    void __real_##name(gomp_fn, void *, unsigned, long, long, long,        \
                       unsigned);                                          \
    void __wrap_##name(gomp_fn fn, void *data, unsigned nt, long start,    \
                       long end, long incr, unsigned flags)                \
    {                                                                      \
        count_fork(nt);                                                      \
        __real_##name(fn, data, nt, start, end, incr, flags);              \
    }
WRAP_LOOP_RUNTIME(GOMP_parallel_loop_runtime)
WRAP_LOOP_RUNTIME(GOMP_parallel_loop_nonmonotonic_runtime)
WRAP_LOOP_RUNTIME(GOMP_parallel_loop_maybe_nonmonotonic_runtime)

void __real_GOMP_parallel_sections(gomp_fn, void *, unsigned, unsigned, unsigned);
void __wrap_GOMP_parallel_sections(gomp_fn fn, void *data, unsigned nt,
                                   unsigned count, unsigned flags)
{
    count_fork(nt);
    __real_GOMP_parallel_sections(fn, data, nt, count, flags);
}

int __real_main(int, char **);

int __wrap_main(int argc, char **argv)
{
    int expect_threaded;
    if (argc == 2 && strcmp(argv[1], "threaded") == 0) {
        expect_threaded = 1;
    } else if (argc == 2 && strcmp(argv[1], "serial") == 0) {
        expect_threaded = 0;
    } else {
        fprintf(stderr, "usage: %s threaded|serial\n", argv[0]);
        return 2;
    }
    char *driver_argv[] = { argv[0], NULL };

    if (omp_get_max_threads() < 2) {
        fprintf(stderr, "FAIL: needs at least 2 OpenMP threads "
                        "(omp_get_max_threads() = %d)\n", omp_get_max_threads());
        return 1;
    }

    phase = PHASE_TOP;
    int rc = __real_main(1, driver_argv);
    phase = PHASE_IGNORE;
    if (rc != 0) {
        fprintf(stderr, "FAIL: driver returned %d at top level\n", rc);
        return 1;
    }

    int active = 0;
    #pragma omp parallel num_threads(2) shared(rc, active)
    {
        #pragma omp single
        {
            active = omp_in_parallel();
            phase = PHASE_NESTED;
            rc = __real_main(1, driver_argv);
            phase = PHASE_IGNORE;
        }
    }
    fflush(stdout);
    if (rc != 0) {
        fprintf(stderr, "FAIL: driver returned %d inside a parallel region\n", rc);
        return 1;
    }
    if (!active) {
        fprintf(stderr, "FAIL: could not open an active two-thread region "
                        "(OMP_THREAD_LIMIT? OMP_NUM_THREADS?), so the nested "
                        "run tested nothing\n");
        return 1;
    }

    int bad = 0;
    printf("# forks: top level %ld, inside a parallel region %ld\n",
           forks[PHASE_TOP], forks[PHASE_NESTED]);
    if (forks[PHASE_NESTED] != 0 || forks_from_active_region != 0) {
        bad = 1;
        printf("FAIL: opened %ld parallel region(s) while already inside one — "
               "a thread gate is missing its !omp_in_parallel() half "
               "(use blas_omp_should_thread())\n", forks[PHASE_NESTED]);
    }
    if (expect_threaded && forks[PHASE_TOP] == 0) {
        bad = 1;
        printf("FAIL: listed as threaded but forked 0 times at top level — "
               "either the driver's sizes no longer reach the thread gate, or "
               "the fork wrappers are not intercepting this runtime; the "
               "nested count above proves nothing\n");
    }
    if (!expect_threaded && forks[PHASE_TOP] != 0) {
        bad = 1;
        printf("FAIL: listed as serial-only but forked %ld time(s) at top "
               "level — remove it from EPBLAS_PARALLEL_NESTED_SERIAL_ONLY\n",
               forks[PHASE_TOP]);
    }
    if (!bad)
        printf("OK: %s\n", expect_threaded
               ? "threads at top level, stays serial inside a parallel region"
               : "serial-only routine, never forks");
    return bad;
}
