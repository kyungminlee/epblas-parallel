# Configure

## Toolchain

| Need | For |
|---|---|
| C / C++ compiler with OpenMP | the overlay kernels (`gcc`/`g++` + `libgomp`). |
| Fortran compiler | required at `project()` time even for `-DBUILD_TESTING=OFF`. |
| `libquadmath` | the kind16 (`__float128`) and multifloats targets. |
| `fypp` on `PATH` | test/bench build only — the drivers are `.fypp`-templated. |
| `taskset`, `objcopy`/`nm`/`ar` (binutils) | perf harness only (pinning + archive namespacing). |
| `gfortran-15` / `g++-15` | perf harness only — the multifloats `mig` leg. |

The pinned production compiler is **gcc/gfortran-15**; CI also exercises -12.
Those two and no others because eplinalg ships a baseline for exactly
`gfortran-12` and `gfortran-15`, and a test build with no baseline has nothing
to A/B against — the rationale lives in `cmake/FetchEplinalgBaseline.cmake`,
which is where the pair is decided. A production build (`-DBUILD_TESTING=OFF`)
needs no baseline and is unconstrained. See [debugging.md](debugging.md) for
why the *build* compiler matters when chasing codegen.

## Options

Override with `-D<option>=<value>` at configure time.

| Option | Default | Effect |
|---|---|---|
| `CMAKE_BUILD_TYPE` | — | set `Release` for tuned kernels. |
| `BUILD_TESTING` | `ON` | build the test/bench suite (needs `fypp` + eplinalg). `OFF` = production-only. |
| `EPBLAS_POSITION_INDEPENDENT_CODE` | `ON` | compile archives `-fPIC`. `OFF` = executable-only static build. |
| `EPBLAS_BUILD_SHARED` | `OFF` | also emit shared `.so` overlays (forces PIC ON). |
| `EPBLAS_PARALLEL_BUILD_multifloats` | `ON` | build the `multifloats` target (fetches `multifloats`); `OFF` skips the fetch. |
| `EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS` | `OFF` | consume an installed `multifloats` via `find_package()` instead of fetching and building it. |
| `EPBLAS_PREFER_IOMP5` | `ON` | use Intel `libiomp5` as the OpenMP runtime when found (GOMP-ABI compatible; hot-team reuse cuts the wakeup tax). |
| `MULTIFLOATS_DIR` | — | local `multifloats` checkout, bypassing the network fetch. |
| `EPBLAS_PARALLEL_MARCH` | `native` | value passed to `-march` for the overlay kernels; empty disables the flag. The default is host-specific — set e.g. `sandybridge` (what `release.yml` uses) for an archive that must run on other CPUs. |
| `EPBLAS_OPENBLAS_MARCH` | `native` | same, for the `epblas-openblas` archives. |
| `EPBLAS_PARALLEL_REGISTER_LONG_TESTS` | `OFF` | register the `perf` and `sweep` tests with ctest (they run for hours); set by the `linux-long` preset. |

## Presets

`CMakePresets.json` ships `configure`/`build` presets (`linux`, `linux-long`,
`release`, `debug`, `asan`) and four `cmake --workflow` chains (configure →
build → labelled ctest):

| Preset | Runs | Wall-clock |
|---|---|---|
| `fuzz` | the correctness gate | ~15 s |
| `perf` | C `perf_*` harnesses | tens of minutes |
| `sweep` | the dual-link perf sweep per family | hours |
| `e2e` | everything above | overnight |

```bash
cmake --workflow --preset fuzz
```

## eplinalg reference (test + benchmark only)

Tests A/B the overlay against eplinalg's migrated baseline, so each target you
want exercised needs that baseline. **You do not stage or install it by hand,
and you do not need an `eplinalg` checkout** — the build downloads a prebuilt
release tarball per built precision into `_deps/eplinalg-<precision>/` and puts
it on `CMAKE_PREFIX_PATH` for you:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # baselines fetched automatically
```

Downloads are cached under `_deps/eplinalg-dl` and extraction is idempotent, so
reconfiguring does not re-fetch. Knobs (all in
[`cmake/FetchEplinalgBaseline.cmake`](../../cmake/FetchEplinalgBaseline.cmake)):

| Variable | Default | Meaning |
|---|---|---|
| `EPBLAS_PARALLEL_FETCH_BASELINE` | `ON` | Fetch at all. `OFF` falls back to whatever you put on `CMAKE_PREFIX_PATH`. |
| `EPLINALG_BASELINE_VERSION` | `v0.19.0` | Release tag to pull. **The single source of truth for the pin** — both CI workflows configure through this module and only forward an optional dispatch override. |
| `EPLINALG_BASELINE_MPI` | `intelmpi` | MPI flavour in the asset name (`seq`, `mpich`, `openmpi`, `intelmpi`), matching what CI tests against. Only selects which asset is downloaded — the baseline packages consumed here have no MPI in their link interface, so no MPI implementation has to be installed. |
| `EPLINALG_BASELINE_REPO` | GitHub eplinalg | Host repo for the releases. |

Two constraints worth knowing. The baseline Targets files key on the **exact**
consumer compiler tag, and releases ship only `gfortran-12` and `gfortran-15`;
building with any other GNU major makes the download 404, and a non-GNU Fortran
compiler skips the fetch entirely and falls back to `CMAKE_PREFIX_PATH`. And
because `EPLINALG_BASELINE_VERSION` is a cache variable, bumping its default in
the CMake file does **not** update an existing build directory — reconfigure
with `-DEPLINALG_BASELINE_VERSION=<tag>` or start a fresh build dir.

The configure log reports which targets are testable; a target whose baseline
package didn't resolve configures cleanly but contributes no tests:

```
-- epblas-parallel: building target kind16
-- epblas-parallel: baseline prefixes added: …/_deps/eplinalg-kind16
-- epblas-parallel: tests enabled for target kind16 (qxblas found)
-- epblas-parallel: eyblas not on CMAKE_PREFIX_PATH — tests for kind10 disabled
```

### Supplying the baseline yourself

Only needed when you're working against an unreleased eplinalg, or on a
compiler/platform with no published baseline. Set
`-DEPBLAS_PARALLEL_FETCH_BASELINE=OFF` and stage one install per target
(`e`→kind10, `q`→kind16, `m`→multifloats):

```bash
# In an eplinalg checkout:
uv run python -m migrator stage /tmp/stage-q --target kind16
cmake -S /tmp/stage-q -B /tmp/stage-q/build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/stage-q/build -j8
cmake --install /tmp/stage-q/build --prefix /opt/eplinalg-q
```

Then configure with the prefixes joined by `;`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DEPBLAS_PARALLEL_FETCH_BASELINE=OFF \
    -DCMAKE_PREFIX_PATH="/opt/eplinalg-e;/opt/eplinalg-q;/opt/eplinalg-m"
```

## multifloats

The multifloats target's kernels call the multifloats C API, which is likewise
fetched rather than vendored: `FetchContent` pulls
`MULTIFLOATS_GIT_TAG` (currently `v0.13.0`; `v0.11.1` is the floor for serving `::mwblas`
to a consumer with no `CXX` enabled) from
`MULTIFLOATS_GIT_REPO`. Point `-DMULTIFLOATS_DIR=<path>` at a local checkout to
build against working changes, or set
`-DEPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS=ON` to consume an installed copy via
`find_package`.

Whichever of the three supplies it, multifloats is built (or found) and never
installed: `cmake --install` puts no multifloats file under the prefix, and the
release tarballs are that install tree. A consumer of the `mw` targets installs
multifloats separately and puts it on `CMAKE_PREFIX_PATH`; one who does not
still gets the `ey`/`qx` targets and a STATUS line (see
[`../user/usage.md`](../user/usage.md)).

The installed Configs require a multifloats at least as new as the one this
build used. multifloats carries two version numbers and both are recorded at
configure time and baked into `epblas-{parallel,openblas}Config.cmake`:

| Number | Example | Read from | Enforced by |
|---|---|---|---|
| CMake package version (multifloats's ABI version) | `2.0.0` | `multifloatsConfigVersion.cmake` | `find_package(multifloats <version> QUIET)` |
| release version | `0.13.0` | `VERSION` in the source tree, or the installed `multifloats/version.h` | comparing against the found package's `multifloats/version.h` |

The release version is not what `find_package` compares, which is why the
Configs check it separately. Both are minimums. multifloats's own version file
is `SameMajorVersion`, so a multifloats with a different ABI major is turned
down by multifloats itself. The configure log prints the recorded pair
(`built against multifloats 0.13.0 (CMake package version 2.0.0)`).
