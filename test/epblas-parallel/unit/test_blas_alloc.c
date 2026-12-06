/* test_blas_alloc.c — the scratch allocator's contract, including the part
 * that ends the process.
 *
 * common/blas_alloc.h promises that an acquire never returns NULL: on failure
 * it prints one line and aborts. Every kernel leans on that (none of them
 * tests an allocation result any more), so the promise is checked here
 * directly rather than through a kernel: ask for a size no machine can
 * supply and require the child to die by SIGABRT with the message on stderr.
 * A size that large fails in the C library on every platform, so no fault
 * injection is needed.
 */
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "blas_alloc.h"
#include "blas_pack_arena.h"

static int failures = 0;

#define CHECK(cond, what)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures;                                                \
            printf("FAIL: %s (%s:%d)\n", what, __FILE__, __LINE__);    \
        }                                                              \
    } while (0)

/* Sizes go through a volatile so the compiler cannot see the constant and
 * warn about (or fold away) an allocation it knows must fail. */
static volatile size_t impossible = SIZE_MAX / 2;
static volatile size_t wraps = SIZE_MAX - 7;

/* The result is published through a volatile so the allocation is observable:
 * a compiler may otherwise delete an unused allocation together with its
 * NULL test, and the child would return without ever asking the heap. */
static void *volatile sink;

static void die_acquire(void)       { sink = blas_scratch_acquire(impossible); }
static void die_acquire_wrap(void)  { sink = blas_scratch_acquire(wraps); }
static void die_zeroed(void)        { sink = blas_scratch_acquire_zeroed(impossible, 1); }
static void die_zeroed_wrap(void)   { sink = blas_scratch_acquire_zeroed(impossible, 16); }
static void die_arena(void)
{
    size_t cap = 0;
    sink = blas_pack_arena_reserve(NULL, &cap, impossible);
}

/* Run `fn` in a child; require death by SIGABRT with the allocator's message. */
static void expect_abort(void (*fn)(void), const char *what)
{
    int fds[2];
    if (pipe(fds) != 0) { CHECK(0, "pipe"); return; }
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) { CHECK(0, "fork"); return; }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        fn();
        _exit(0);       /* the acquire returned: the contract is broken */
    }
    close(fds[1]);
    char buf[512];
    size_t used = 0;
    ssize_t got;
    while (used < sizeof buf - 1 &&
           (got = read(fds[0], buf + used, sizeof buf - 1 - used)) > 0)
        used += (size_t)got;
    buf[used] = '\0';
    close(fds[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    if (!(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT)) {
        ++failures;
        printf("FAIL: %s: child must die by SIGABRT (wait status 0x%x)\n",
               what, (unsigned)status);
    }
    if (strstr(buf, "epblas-parallel: scratch allocation of") == NULL ||
        strstr(buf, "bytes failed") == NULL) {
        ++failures;
        printf("FAIL: %s: message missing from stderr (got \"%s\")\n", what, buf);
    }
}

int main(void)
{
    /* Ordinary requests: usable, aligned, releasable. */
    static const size_t sizes[] = {0, 1, 63, 64, 65, 4096, 1000003};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        unsigned char *p = blas_scratch_acquire(sizes[i]);
        CHECK(p != NULL, "acquire returns a block");
        CHECK(((uintptr_t)p & 63) == 0, "acquire is 64-byte aligned");
        if (sizes[i]) { p[0] = 1; p[sizes[i] - 1] = 2; }
        blas_scratch_release(p);
    }

    /* Zeroed requests, including the zero-count and zero-size corners. */
    unsigned char *z = blas_scratch_acquire_zeroed(1000, 16);
    int all_zero = 1;
    for (size_t i = 0; i < 16000; ++i) all_zero &= (z[i] == 0);
    CHECK(all_zero, "acquire_zeroed is zeroed");
    blas_scratch_release(z);
    z = blas_scratch_acquire_zeroed(0, 16);
    CHECK(z != NULL, "acquire_zeroed(0, n) returns a block");
    blas_scratch_release(z);
    z = blas_scratch_acquire_zeroed(16, 0);
    CHECK(z != NULL, "acquire_zeroed(n, 0) returns a block");
    blas_scratch_release(z);
    blas_scratch_release(NULL);

    /* Arena: grows on demand with headroom, then stays put. */
    size_t cap = 0;
    void *arena = blas_pack_arena_reserve(NULL, &cap, 1000);
    CHECK(arena != NULL && cap >= 1000, "arena reserves at least the request");
    CHECK(((uintptr_t)arena & 63) == 0, "arena is 64-byte aligned");
    size_t cap0 = cap;
    void *same = blas_pack_arena_reserve(arena, &cap, cap0);
    CHECK(same == arena && cap == cap0, "arena is unchanged when it already fits");
    arena = blas_pack_arena_reserve(arena, &cap, cap0 + 1);
    CHECK(arena != NULL && cap >= cap0 + 1, "arena grows past its capacity");
    blas_scratch_release(arena);

    /* Failure: the process ends, loudly. */
    expect_abort(die_acquire, "acquire(impossible)");
    expect_abort(die_acquire_wrap, "acquire(size that wraps when rounded)");
    expect_abort(die_zeroed, "acquire_zeroed(impossible, 1)");
    expect_abort(die_zeroed_wrap, "acquire_zeroed(product overflows)");
    expect_abort(die_arena, "pack arena reserve(impossible)");

    if (failures) {
        printf("FAILED: %d check(s)\n", failures);
        return 1;
    }
    printf("OK: scratch allocator contract holds (aligned, zeroed, aborts on failure)\n");
    return 0;
}
