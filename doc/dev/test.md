# Test

Two kinds of testing: **correctness** (the fuzz gate — run after every change)
and **performance** (the dual-link perf harness — run when you touch a hot
path).

## Correctness: the fuzz gate

Each fuzz driver A/Bs the overlay against eplinalg's migrated netlib baseline
over randomized dims/args and fails if any case differs from the baseline by
more than a small eps-scaled tolerance (or is NaN); the pure-move `copy`/`swap`
drivers and the integer `i?amax` drivers compare exactly. This is the
correctness gate.

```bash
cmake --workflow --preset fuzz                    # configure + build + gate
ctest --preset fuzz                               # re-run the gate, no rebuild
BLAS_FUZZ_SEED=42 ctest --test-dir build -L fuzz  # one fixed seed
BLAS_FUZZ_SEED=42 ctest --test-dir build -L fuzz -R qtrmm   # one routine
```

| Env | Default | Effect |
|---|---|---|
| `BLAS_FUZZ_SEED` | time-seeded | fix the RNG for a reproducible run. **Always set it when reproducing a failure.** |
| `BLAS_FUZZ_CASES` | `200` | randomized cases per test. |

CI (`.github/workflows/ci.yml`) runs the gate on every push to `main`/`develop`
across gcc/gfortran **-12 and -15** and the seed rotation `1 7 42 1234
20240617`. Clear a fix locally the same way:

```bash
for s in 1 7 42 1234 20240617; do BLAS_FUZZ_SEED=$s ctest --test-dir build -L fuzz -R <routine> || break; done
```

## Source lints

Six checks carry the label `lint` and run alongside the fuzz gate. They guard
invariants the build cannot: things that are *correct* in every configuration
this project compiles, and wrong in one it does not — or, in one case, simply
absent, where the build's own file glob means absence compiles fine.

```bash
ctest --test-dir build -L lint          # ~1 s; the ILP64 pair guard reads the built archives
ctest --test-dir build -L 'fuzz|lint'   # the full gate
```

| Test | Script | Holds |
|---|---|---|
| `epblas_parallel_int_boundary_guard` | `test/check_int_boundary.py` | `int`/`ptrdiff_t` boundaries stay explicit where a Fortran `INTEGER` meets a C index. |
| `epblas_openblas_common_drift_guard` | `test/check_openblas_common_drift.py` | The e/q L3 commons in `src/epblas-openblas/common/` stay identical under family normalization. |
| `epblas_parallel_config_template_guard` | `test/check_config_template_drift.py` | The two `Config.cmake.in` templates keep the same control flow. |
| `epblas_parallel_doc_citation_guard` | `test/check_doc_citations.py` | Every `Addendum N` / `Rule N` cited in `src/` resolves to [tuning.md](tuning.md), and no entry is orphaned. |
| `epblas_parallel_ilp64_pair_guard` | `test/check_ilp64_pairs.py` | The LP64/ILP64 target pairs stay in step. |
| `epblas_parallel_perf_driver_parity_guard` | `test/check_perf_driver_parity.py` | Every `benchmark/drivers/target_kind10/perf_*.c` has its kind16 and multifloats twin, matching under the family projection. |

Four of the six exist because a duplication was kept on purpose — the OpenBLAS
port stays readable against upstream, the Config templates keep one canonical
explanation and one cross-reference, the tuning findings stay cited rather than
restated, the perf drivers stay one-file-per-routine so tuning a size list is a
one-file edit. A guard is what makes "keep it duplicated" a maintainable
decision instead of a slow leak; if you add a copy, add its guard.

The perf-driver guard is the one that catches an *absence* rather than a drift,
and that is the harder failure: `test/epblas-parallel/CMakeLists.txt` globs the
driver directory, so a routine with no driver on a target builds, links and
passes everything — the timing instrument is simply blind there. `4e3218c` is
the precedent, where the same gap in the dual harness hid a real regression on
the complex `syrk`/`syr2k` twins until the gap closed.

## Performance

A change to a hot path is not done until it is re-timed. Performance has its own
doc — [benchmark.md](benchmark.md) — covering the dual-link harness, the
pass/fail bars, and how to run it, with the full runbook and rationale in
`benchmark/dual/`. The everyday cycle after a kernel change:

```bash
benchmark/dual/update_routine.sh e etbsv     # re-time + refresh doc/dev/benchmark/results.md
```

`ctest -L perf` and `ctest -L sweep` match no tests in a hand-configured tree:
those tests are registered only with `-DEPBLAS_PARALLEL_REGISTER_LONG_TESTS=ON`,
which the `perf`/`sweep`/`e2e` presets set through `linux-long`
([configure.md](configure.md)).
