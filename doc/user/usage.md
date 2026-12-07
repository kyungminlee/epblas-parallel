# Usage — consuming from CMake

```cmake
find_package(epblas-parallel REQUIRED)

add_executable(myapp main.f90)
target_link_libraries(myapp PRIVATE epblas-parallel::qxblas)  # kind16 overlay
```

`epblas-parallel::{ey,qx,mw}blas` is an INTERFACE composite that
`--whole-archive`-wraps the overlay archive, so every Fortran-callable symbol
lands in your binary. The overlay covers the full eplinalg baseline surface
(`eplinalg::{ey,qx,mw}blas` at the pinned v0.19.0), so the composite is a
**drop-in replacement** — same symbols, faster implementations.
`find_package(epblas-parallel)` does not chase any eplinalg package; production
consumers do not need eplinalg installed.

A version request works as usual — `find_package(epblas-parallel 0.16 REQUIRED)`
— and is honoured with `SameMinorVersion` compatibility: an install accepts a
request with the same `MAJOR.MINOR` and a `PATCH` no newer than its own. On
`0.x` a minor bump can carry a feature or a break (see
[../dev/release.md](../dev/release.md)), so `0.16` and `0.17` are deliberately
not interchangeable.

Pick the target for your precision — see [api/](api/index.md) for the naming:

| Target | Precision | Type |
|---|---|---|
| `epblas-parallel::eyblas` | kind10 | 80-bit `long double` |
| `epblas-parallel::qxblas` | kind16 | `__float128` |
| `epblas-parallel::mwblas` | multifloats | double-double |

## Enabled languages

`find_package(epblas-parallel)` needs at least one of `C`, `Fortran`, or `CXX`
in your `project()` — it resolves the OpenMP runtime through whichever you
have, so a Fortran-only or C-only project is fine and needs no extra
languages.

That includes `epblas-parallel::mwblas`. The multifloats overlay is C++
underneath, but its exported surface is the same Fortran-callable BLAS ABI as
the other two, and the archive names the C++ runtime it was built against in
its own link interface — so a `LANGUAGES C` or `LANGUAGES Fortran` project
links it without enabling `CXX`. Enabling `CXX` is not required and does not
change what you get.

What `::mwblas` does need is its own dependencies: multifloats and an OpenMP
runtime. multifloats is not part of this package's install tree or tarballs —
install it separately and put its prefix on `CMAKE_PREFIX_PATH` — and it must
be at least the release this package was built against (v0.14.0 for the
current tarballs; the STATUS line names the required version when yours is
older). If either fails to resolve,
`find_package(epblas-parallel REQUIRED)` still succeeds — you get a STATUS line
naming what was missing, only `::mwblas` goes away, and `::eyblas` /
`::qxblas` are unaffected. The usual cause is multifloats itself: it is not on
`CMAKE_PREFIX_PATH`, it is older than required, or its Config — which selects
the installed archive by compiler tag when it was built with LTO — has no
archive for your compiler. Installing multifloats with
`-DMULTIFLOATS_USE_LTO=OFF` resolves the last one.

Four complete, buildable consumers ship in the repo — `example/` (C),
`example/fortran/` (Fortran), `example/cxx/` (C + CXX), and
`example/openblas/` (C, consuming the reference package below) — and all four
link `::mwblas` alongside `::eyblas`. `epblas-openblas` follows the same rules.

## Requesting a version

Both packages install a `ConfigVersion.cmake`, so a version request works:

```cmake
find_package(epblas-parallel 0.16 REQUIRED)
```

Compatibility is `SameMinorVersion` — a request is satisfied by any patch
release of the same minor, and `0.17` will not satisfy a request for `0.16`.
On `0.x` the minor is this project's feature-and-breakage axis (see
`doc/dev/release.md`), so requesting the minor you developed against is the
useful form.

## Falling back to the serial baseline

To use the plain serial migrated BLAS instead, depend on eplinalg directly:

```cmake
find_package(qxblas REQUIRED)
target_link_libraries(myapp PRIVATE eplinalg::qxblas)
```

## The OpenBLAS reference (A/B only)

`epblas-openblas` is an independent reference package for A/B comparison, not a
production dependency:

```cmake
find_package(epblas-openblas REQUIRED)
target_link_libraries(bench PRIVATE epblas-openblas::eyblas)  # or ::qxblas / ::mwblas
```

It is versioned and installed out of the same configure as `epblas-parallel`,
so the two always carry the same version, and everything above about enabled
languages, `::mwblas`, and version requests applies unchanged.
`example/openblas/` is a complete consumer of it.

The reference archives export the same Fortran-ABI symbols as the overlays —
that is what makes them swappable in an A/B benchmark, and it also means the
two packages cannot share a link line. Link one or the other; to compare both
in one process, see `benchmark/dual/`.
