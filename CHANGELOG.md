# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with 0.x
semantics (minor = feature, patch = fix).

## [Unreleased]

### Fixed
- `qtrmv` / `xtrmv` (kind16), upper no-transpose, `n >= 320`: the block path
  partitioned the columns for the requested team and indexed the partition by
  thread id, so a team shorter than requested (`OMP_THREAD_LIMIT`,
  `OMP_DYNAMIC`) skipped whole column ranges and returned a wrong vector. The
  blocks are now handed out by a worksharing loop. Results at a full team are
  bit-identical to before.
- Threaded `ieamax` / `iyamax` / `iqamax` / `ixamax` now return the same index
  as the serial scan when `x` contains NaN. A slice whose first element was
  NaN used to be dropped from the reduction.
- The same defect in the `epblas-openblas` ports: threaded `ieamax`, `iyamax`,
  `iqamax`, `ixamax`, `imamax` and `iwamax` could return the index of a NaN
  that opened a slice after the first. They now agree with the serial scan.
- `egbmv` / `ygbmv` / `qgbmv` / `xgbmv`, transposed unit-stride path: no longer
  opens a nested parallel region when called from inside one.
- `epblas-openblas` kind16 and multifloats Level-3 drivers (22 routines): a
  failed pack-buffer allocation used to return with `C` scaled by `beta` and
  not updated. They now allocate before the beta pass and abort with a
  message, as the kind10 drivers already did.

### Changed
- The installed targets no longer pass compile flags on to consumers. OpenMP
  and multifloats were PUBLIC link dependencies of the archives, so their
  usage requirements came along: `-fopenmp` on the consumer's own sources,
  and for the `mw` targets multifloats' include directory, `cxx_std_17` and
  (from 0.12.0) `-ffp-contract=off`. Both are now link-only
  (`$<LINK_ONLY:...>` in the exported targets): the libraries still reach the
  consumer's link line, nothing reaches its compile line. A consumer that
  uses OpenMP or the multifloats headers itself must now say so
  (`find_package(OpenMP)`, `multifloats::multifloats`).
- Pinned multifloats moves v0.11.1 → v0.13.0 (`MULTIFLOATS_GIT_TAG`). The
  CMake package version is unchanged (2.0.0), so it is a drop-in for the
  build; two things follow from it:
  - the installed Configs require the built-against release as a minimum, so
    consumers of the `mw` targets now need multifloats >= 0.13.0;
  - multifloats >= 0.12.0 exports `-ffp-contract=off` to its consumers, and
    it overrides the `-ffp-contract=on` the `m`/`w` kernels were compiled
    with. The fuzz and nested suites pass unchanged.
- `cmake --install` no longer installs multifloats. Until now a source install
  put the FetchContent-built multifloats package (headers, LTO archive, CMake
  package, docs) under the prefix, and the release tarballs removed it again
  with a `tar --exclude` list. Consumers of the `mw` targets install
  multifloats themselves and put it on `CMAKE_PREFIX_PATH`, for source
  installs as for tarballs; without it the `ey`/`qx` targets still work and
  the `mw` targets are reported unavailable.
- The installed Configs require a multifloats at least as new as the one the
  package was built against, on both of multifloats's version numbers: its
  CMake package version (`2.0.0` today) through `find_package`, and its
  release version (`0.11.1`) through the found package's
  `multifloats/version.h`. An older multifloats leaves the `mw` targets
  unavailable with a STATUS line naming the required version. Previously any
  multifloats was accepted.
- Release tarballs are made by `.github/scripts/package-tarball.sh`, with no
  exclude list. CI runs the same script on every push and then builds every
  example against the unpacked tarball, with multifloats installed into a
  separate prefix; it also checks the cases with no multifloats and with an
  older or newer one (`.github/scripts/consume-tarball.sh`). CI used to
  consume the raw install tree, and the tarball was built only at tag time.
- The release workflow fails if the tag does not match `VERSION`, and if any
  `multifloats` path is in a tarball. The unused `tag` dispatch input is gone.
- `epblas-parallel` ends the process with a message on stderr when a scratch
  allocation fails, in every kernel. Kernels used to improvise: some returned
  with the output partly updated, some skipped worksharing constructs the rest
  of the team was waiting in. All scratch now comes from
  `common/blas_alloc.h`, and `test/check_raw_alloc.py` (label `lint`) rejects a
  raw `malloc`/`calloc`/`aligned_alloc`/`free` elsewhere in that tree.
- New test label `nested` (GCC with a linker that has `--wrap`): every perf
  driver is run at top level and again from inside a parallel region, counting
  the teams it asks the OpenMP runtime for. A routine that forks inside the
  region fails, and so does a threaded routine that never forks at top level.
  CI runs it once per compiler.
- Fuzz coverage: `trmv` sizes reach the kind16 block path (320 and up);
  `i?amax` vectors carry NaNs on one case in eight; `gbmv` draws a case that
  crosses the `epblas-openblas` gate; the multifloats rank-1/rank-2 drivers
  reach the `epblas-openblas` gates; every multifloats driver draws zero
  extents.
- `check_int_boundary.py` flags a hand-indexed partition walk next to a
  worksharing loop.
- Fuzz drivers treat a NaN error as a failure; the comparison they used could
  never see one. Rank-1/rank-2, `hbmv` and complex `tbmv` fuzz sizes now reach
  the `epblas-openblas` thread gates.
- `check_openblas_common_drift.py` and `check_perf_driver_parity.py` fail on a
  missing input instead of reporting OK over nothing, and the drift lint no
  longer accepts the other family's scalar type.
- `render_scoreboard.py` refuses a render that would drop routines from an
  existing board (`--allow-shrink` overrides); `run_dual.sh` exits 2 when a
  requested routine has no driver.

## [0.17.2] - 2026-08-04

### Removed
- The release tarballs no longer bundle the FetchContent-built multifloats
  package (`libmultifloats-lto-*.a`, `include/multifloats/` and the
  `include/multifloats.h` umbrella header, `lib/cmake/multifloats/`,
  `share/doc/multifloats/`). multifloats is an
  external dependency with its own releases, and the LTO archives are
  GCC-version-locked bytecode that only the exact builder toolchain can
  consume. The whole bundle goes as one unit — shipping the CMake package
  dir without its archives would turn `find_package(multifloats)` from the
  Config's soft "mw unavailable" degrade into a hard import-check error.
  Consumers of the `mw` targets install multifloats themselves and put it
  on `CMAKE_PREFIX_PATH`.

## [0.17.0] - 2026-08-03

### Added
- `example/openblas/`, a standalone `LANGUAGES C` consumer of
  `epblas-openblas`, wired into the CI install-and-consume step beside the
  other three. Until now every shipped consumer used `epblas-parallel`, while
  `epblas-openblas` ships its own Config, its own two export sets and its own
  ConfigVersion file — near-copies of the epblas-parallel ones, which is
  exactly the shape where a fix lands in one copy and not the other with
  nothing to notice. It links `::mwblas` alongside `::eyblas` from a project
  with no `CXX`, so it covers the reference package's C++ half — multifloats,
  the self-named C++ runtime, libm, and the Config's OpenMP forwarding — on
  the same terms the C overlay example covers the production one.
- A version request in the two C examples, from a cache variable that CI fills
  with the contents of the `VERSION` file. Shipping `ConfigVersion.cmake` in
  0.16.1 fixed the defect but left it untested: no example passed a version,
  and `find_package()` never opens the version file unless one is requested —
  so the file could stop being installed and every example would still pass.
  The version is injected rather than written into the examples because
  compatibility is `SameMinorVersion`: a literal would expire at the next minor
  bump. `example/fortran/` and `example/cxx/` keep their bare
  `find_package()`; what those two exist to pin is their `project()` language
  set, and this way both forms of the call stay covered.

### Changed
- `mgemm_` and `wgemm_` thread over the M axis with a team-balanced MC cap
  instead of the old jc-axis loop, which offered only `ceil(N/256)` work
  units and left threads idle at practical sizes. The serial delegate is
  unchanged and bit-identical; the parallel path packs the shared B panels
  cooperatively from one persistent arena and keeps per-worker A arenas.
  6-thread speedup at N=512 rises from 1.9x to 6.8x (`wgemm_`), with the
  same shape for `mgemm_`; verified thread-count independent by a 672-case
  bit-identity probe across 1-12 threads.
- Threading rebalance across the Level-3 families, implementing the audit
  items with the largest measured wins: `blas_omp_panel_width` sizes panels
  from the number of full parallel rounds so no round ends ragged with idle
  threads; the m/w rank-2k and herk/her2k drivers cap their column panels
  the way the syrk twins already did (small sizes were near-serial before,
  up to 7.9x wall gain at 6 threads); the triangular row splits in the
  kind16 x* and kind10 e* rank-k families are area-balanced, lifting
  6-thread speedup from ~3x to 5.3-6.1x (x*) and 3.7-3.8x (e*); the eight
  O(j)-cost beta quick-path loops schedule round-robin; and the threaded
  `ygemm` TT path reuses a grow-only 4 MB per-thread pack arena instead of
  allocating a k x n transpose buffer every call (128 MB at N=K=2048).
  Single-thread results are bit-identical throughout; only the panel-width
  changes move 6-thread results, at the rounding level (normwise within a
  few ulps of the working precision, quantified per checkpoint).

### Fixed
- 70 Level-2 files partitioned work by the *requested* OpenMP team size but
  executed by thread id, so a short-delivered team (`OMP_DYNAMIC`,
  `OMP_THREAD_LIMIT`, nested regions, pool pressure) silently zeroed the
  slices whose ids never arrived. They now workshare over the slice index
  with `omp for`, which executes every iteration regardless of the
  delivered team; slice boundaries and reduce order are unchanged, so the
  previously-correct path is bit-identical. 450 short-team fuzz variants
  (`LABELS shortteam`) and a region-scoped lint in `check_int_boundary.py`
  keep the class from shipping again.
- 39 threading gates across 24 Level-2 files opened `#pragma omp parallel`
  behind a bare availability check and would fork nested teams when called
  from inside a caller's parallel region. They now gate on
  `blas_omp_should_thread()`, which is exactly the old predicate outside a
  parallel region.

## [0.16.1] - 2026-08-02

### Fixed
- Both installed packages now ship a `ConfigVersion.cmake`, so
  `find_package(epblas-parallel 0.16 REQUIRED)` works. Previously neither
  package carried a version that CMake could see — the version reached the
  generated `epblas-parallel/version.h` but stopped there, `install(FILES)`
  shipped only the Config file, and `write_basic_package_version_file` was
  never called despite `CMakePackageConfigHelpers` being included. CMake found
  the config, read `version: unknown`, and rejected it. That applied to *any*
  version argument, not just a too-new one, so the only form that worked was
  the bare version-less `find_package(epblas-parallel)` — which is what the
  shipped examples happen to use, and why in-tree CI never saw it. Compatibility
  is `SameMinorVersion` rather than the more usual `SameMajorVersion`: this
  project is on `0.x`, where `doc/dev/release.md` makes minor the
  feature-and-breakage axis, so treating every `0.y` as interchangeable would
  contradict its own release policy.

## [0.16.0] - 2026-08-02

### Fixed
- The installed `epblas-parallel` package is now actually consumable. Building
  the shipped `example/` against an install tree failed at all three stages,
  none of which in-tree CI could see (its tests include from the build tree and
  link through the gfortran driver):
  - `epblas-parallelConfig.cmake` imposed the whole C++ half of the package on
    every consumer whenever the multifloats target was built: it demanded the
    OpenMP `CXX` component and `find_dependency(multifloats)` unconditionally,
    so a `project(... LANGUAGES C)` consumer could not configure at all — even
    one linking nothing but `epblas-parallel::eyblas`. The C++ dependencies are
    now resolved in a block of their own, and the `mw` targets moved to their
    own export set (`epblas-parallelCxxTargets.cmake`) so that skipping them
    leaves the C targets fully usable instead of setting
    `epblas-parallel_FOUND` to `FALSE` for the entire package.
  - A Fortran-only consumer — `project(... LANGUAGES Fortran)`, the shape
    `doc/user/usage.md` documents as primary — could not use the package at
    all: every exported target names `OpenMP::OpenMP_C`, which `FindOpenMP`
    cannot produce for a language `project()` never enabled, so `find_package`
    succeeded and the generate step then failed on a missing imported target.
    The Config now probes OpenMP with a language the consumer actually has
    (`Fortran` or `CXX`) and forwards `OpenMP::OpenMP_C` to it; the runtime is
    the same library either way, and `-fopenmp` stays scoped by
    `$<COMPILE_LANGUAGE:…>` so nothing leaks into the wrong compiler.
  - `epblas-openblas`, the A/B reference package, was unusable for the same
    reasons and additionally resolved no dependencies at all — its Config
    included the Targets file directly, so `find_package(epblas-openblas)` set
    `epblas-openblas_FOUND` to `FALSE` on a missing `multifloats::multifloats`
    even for a consumer wanting only `::eyblas`. It now carries the same
    OpenMP resolution and the same C / C++ export split as
    `epblas-parallel`.
  - `install(TARGETS)` had no `INCLUDES DESTINATION`, leaving the installed
    `epblas-parallel/version.h` unreachable (`#include` failed for every
    consumer).
  - The overlay archives call `sqrt`/`sqrtl` but did not link `m`, so consumers
    hit `undefined reference to sqrtl` from `enrm2`, `eynrm2`, `yrotg`,
    `yhemv`, `espmv`, and `yhpmv`. All three overlays now carry `m` in their
    public link interface.
- A `CXX`-enabled consumer whose C++ dependencies do not resolve no longer
  loses the whole package. Both Configs resolved their C++ half with
  `find_dependency`, which forwards the consumer's `REQUIRED` and aborts with
  `<pkg>_FOUND = FALSE` — so an unusable multifloats took `::eyblas` and
  `::qxblas` down with it despite having nothing to do with them. That case is
  reachable in practice: multifloats' Config keys on the consumer's C++
  compiler tag when the bundled build used LTO. The C++ dependencies are now
  resolved softly with `find_package(… QUIET)`, and a miss degrades to a STATUS
  line naming what was missing plus an unavailable `mw`, never to a failed
  package.
- `epblas-parallel::mwblas` and `epblas-openblas::mwblas` no longer require the
  consumer to enable `CXX`. The overlay is C++ inside, but its exported surface
  is the same Fortran-callable BLAS ABI as `ey` and `qx`, so a `LANGUAGES C` or
  `LANGUAGES Fortran` project had no business losing a third of the package to
  a packaging detail — especially not the Fortran-only shape `doc/user/usage.md`
  documents as primary. Two things had to change for that to hold:
  - The archive's own C++ runtime symbols (`__cxa_guard_acquire` from the
    runtime AVX2/FMA dispatch, `__gxx_personality_v0`) are now named in the
    exported link interface. A C linker driver supplies no C++ runtime and the
    consumer cannot be expected to know which one this archive was built
    against, so leaving it implicit was a defect in the package rather than in
    the consumer. The name is read out of `CMAKE_CXX_IMPLICIT_LINK_LIBRARIES`,
    not hard-coded to `stdc++`, so a libc++ toolchain exports `c++`.
  - `OpenMP::OpenMP_CXX`, which `mwblas` names and `FindOpenMP` cannot produce
    without `CXX`, is now probe-and-forwarded exactly like `OpenMP::OpenMP_C`
    above.

  What remains is a capability check rather than a language check: the Config
  asks only whether multifloats and OpenMP resolve, and degrades to the STATUS
  line above when they do not. The remaining way to land there is a multifloats
  older than v0.11.1, which derives its LTO archive tag from `CXX` alone and so
  reports no matching build to a consumer that enabled none — hence the pin
  bump below.

### Added
- `example/fortran/`, a Fortran-only standalone consumer beside the existing
  C one, and `example/cxx/`, a `LANGUAGES C CXX` one. CI now installs the build
  and drives all three examples against the install tree, so the consumer path
  that all of the above broke on is guarded for each language shape.
- All three examples link `::mwblas` alongside `::eyblas`. Both halves of that
  matter: reaching the second export set at all is what catches a broken or
  missing `epblas-parallelCxxTargets.cmake`, and keeping `::eyblas` on the same
  link line is what makes a regression back to package-wide failure visible
  rather than silent. The C and Fortran rows additionally hold the mw overlay
  to the same contract as ey and qx — C++ inside, usable with no `CXX` enabled.

### Changed
- Dependency pins moved to current releases: the eplinalg baseline
  (`EPLINALG_BASELINE_VERSION`) v0.8.0 → v0.19.0 and `MULTIFLOATS_GIT_TAG`
  v0.8.1 → v0.11.1. Both are drop-in: the baseline exports the same package
  names, imported targets, and symbol sets, and the multifloats C API is
  unchanged. v0.11.1 is now a floor rather than a preference — it is the
  release whose Config falls back CXX → C → Fortran when selecting its LTO
  archive, without which `::mwblas` cannot be served to a consumer that enables
  no `CXX`.
- Developer documentation now describes the baseline as fetched automatically
  at configure time rather than staged and installed by hand. The old
  `migrator stage` + `CMAKE_PREFIX_PATH=/opt/eplinalg-*` recipe survives only
  as the `-DEPBLAS_PARALLEL_FETCH_BASELINE=OFF` escape hatch, and
  `doc/dev/configure.md` gains a `multifloats` section covering
  `MULTIFLOATS_GIT_TAG` / `MULTIFLOATS_DIR` /
  `EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS`.
- `EPLINALG_BASELINE_MPI` now defaults to `intelmpi`, the flavour CI validates
  against, instead of `mpich`, which matched neither CI nor a typical developer
  box. The flavour only selects which release asset is downloaded; the baseline
  packages this project consumes carry no MPI in their link interface, so no
  MPI implementation needs to be installed for any value.
- multifloats is fetched with `FetchContent_MakeAvailable` on CMake ≥ 3.28.
  The single-argument `FetchContent_Populate` path is deprecated (CMP0169) and
  slated for removal; it is now used only on the 3.25–3.27 range that has no
  alternative.

## [0.15.0] - 2026-07-24

### Changed
- Documentation toolchain converged on the scheme shared with eplinalg and
  multifloats: `doc/build.sh` is the canonical build entry (substituting the
  `VERSION` file into `conf.py.in` / `Doxyfile.in`), and the furo/MyST
  Sphinx site covers both the user and developer guides. A new Docs
  workflow publishes the rendered HTML to GitHub Pages
  (https://kyungminlee.github.io/epblas-parallel/), and CI gains a docs
  build check via the shared composite action.

### Removed
- The `…-docs-html.tar.gz` release asset and the docs job in the release
  workflow — GitHub Pages is now the sole channel for rendered HTML. The
  Markdown documentation still ships in every install tree under
  `share/doc/epblas-parallel/`.

## [0.14.0] - 2026-07-20

### Added
- User documentation ships with the binary releases: `cmake --install` now
  places README, LICENSE, CHANGELOG, and the Markdown user guide under
  `share/doc/epblas-parallel/`, and the release workflow renders the
  Sphinx/Doxygen HTML manual as a separate `…-docs-html.tar.gz` asset (a
  docs-toolchain failure never blocks the binary release).

## [0.13.0] - 2026-07-19

### Fixed
- The multifloats `mspmv` threaded unit-stride Lower path (`n >= 256`) passed
  an absolute row base to column-relative SIMD kernels, reading ahead of each
  column and producing wrong results; it now derives the per-column packed
  base. The salted fuzz workload pins this path on every seed.
- The fuzz log-uniform size draw now includes its upper bound, and the complex
  TRMM/TRSM checkers guard against NaN-poisoned comparisons.
- The eplinalg baseline fetch retries transient release-CDN failures (three
  attempts with backoff and an inactivity timeout) instead of failing the
  configure on the first "SSL connect error".

### Changed
- Repo-wide cleanup pass (~600 files): stale hidden-length ABI banners, dead
  helpers and phantom env knobs, and cmp5-era benchmark remnants removed;
  reduction/rotation helpers use branchless absolute value; the multifloats
  L1 reductions share a pre-initialized partial-reduce in `mf_omp`.
- The openblas-leg L3 drivers perform all pack allocations before any
  in-place prescale and fail loudly instead of silently corrupting operands;
  the parallel m/wgemm fall back to the serial path on allocation failure.
- Benchmark drivers report bare ns/call only (dead FLOP/GF-s scaffolding and
  the JSON emitter removed); the dual harness honors an `NSDIR` override.

### Added
- Shared per-kind tuning headers (`eblas_tuning.h`, `qblas_tuning.h`,
  `mblas_tuning.h`) centralizing the openblas-leg threading thresholds.
- Salted fuzz sizing steers every 8th case into the OMP-gated regime across
  48 bodies, deterministically covering formerly unreachable threaded paths.
- `cmake/EpblasKindHelpers.cmake` dedups the six per-kind CMakeLists; CI and
  the release workflow share a composite setup action; the eplinalg baseline
  pin is single-sourced in `cmake/FetchEplinalgBaseline.cmake`.

## [0.12.0] - 2026-07-17

### Changed
- Enforced the "int is boundary-only" convention across the overlay kernels:
  the 131 internal bare-`int` violations flagged by the boundary linter are now
  `ptrdiff_t` (numeric sizes/indices/strides) or `bool` (logical flags);
  fixed-width Fortran-ABI `int` is confined to `common/` (facade + `blas_omp`).
  Covers the kind16 xtrsm L-side packed driver, perf-verified neutral against
  the `int` baseline (`par` at parity with `ob` at OMP=1 and OMP=4).

### Added
- CI and the release workflow now run the static `epblas_parallel_int_boundary_guard`
  check via `ctest -L lint` (ahead of the fuzz rotation), so a bare `int`
  slipping into an overlay kernel blocks the build.

### Fixed
- The complex-TRSM fuzz body now draws sizes up to 160 and salts cases into the
  `m >= XTRSM_PACKED_MIN_M` (128) regime, so the xtrsm L-side packed driver —
  previously never reached by fuzz (`m,n <= 96`) — is exercised on every seed.

### Removed
- Retired the cmp5 harness's historical scoreboard reports.

## [0.11.0] - 2026-07-16

### Changed
- Restructured the repository to a standard C/C++/CMake layout: `tests/` →
  `test/`, `bench/` → `benchmark/`, `scripts/` folded into `benchmark/`,
  `reports/dual_scoreboard.md` → `doc/dev/benchmark/results.md`.
- The version is now sourced from a single top-level `VERSION` file; CMake and
  the generated `epblas-parallel/version.h` read from it.
- Raised the CI and release `ctest` timeout guards so a contended GitHub
  runner finishes the fuzz rotation instead of failing spuriously.

### Added
- `LICENSE` (MIT), `CHANGELOG.md`, `CONTRIBUTING.md`, and editor/tooling
  config (`.clang-format`, `.clang-tidy`, `.editorconfig`).
- Developer and user documentation trees under `doc/dev/` and `doc/user/`,
  plus Sphinx/Doxygen scaffolding.

## [0.10.0]

- Two-letter `eplinalg` v0.8.0 naming convention across targets, files, and
  baseline references (`epblas-parallel::{ey,qx,mw}blas`).

Earlier releases predate this changelog; see `git tag` (`v0.4.0`–`v0.10.0`)
and the commit history.
