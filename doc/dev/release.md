# Release

Versioning is semver on `0.x`: **patch = fix, minor = feature**. The version
lives in the top-level `VERSION` file — the single source of truth that CMake
(`project(... VERSION)`), the installed package config, and the generated
`epblas-parallel/version.h` all read from. Also add a `CHANGELOG.md` entry.

## Ritual

1. Land the change on `develop` (its own commit), green on the fuzz gate.
2. Bump the version in its own commit — edit the `VERSION` file (one line) and
   move the `CHANGELOG.md` "Unreleased" entries under the new version:
   ```
   Bump project version to X.Y.Z for the release   # VERSION + CHANGELOG.md
   ```
3. Fast-forward `main` and tag:
   ```bash
   git checkout main && git merge --ff-only develop
   git tag vX.Y.Z                       # lightweight tag on the bump commit
   git push origin develop main vX.Y.Z
   ```
4. The tag push triggers **`.github/workflows/release.yml`** ("Release
   Libraries"): it builds the overlay per compiler, the gfortran-15 slot runs
   `ctest -L fuzz` as the release correctness signal, and it publishes the
   GitHub release with per-compiler tarballs
   (`epblas-parallel-<compiler>-linux-x86_64.tar.gz`) plus a combined tarball.
   The tarballs do not include `multifloats`; consumers who want the `mw`
   targets install it themselves.

## Packaging

A tarball is the install tree, archived as it is by
`.github/scripts/package-tarball.sh <install-tree> <tarball>`. `release.yml`
runs it for each per-compiler tarball and for the combined one. `ci.yml` runs
it on every push, deletes the install tree, and hands the tarball to
`.github/scripts/consume-tarball.sh`, which unpacks it and builds against it —
so the packaging commands a release uses have been exercised before the tag.

`cmake --install` does not install `multifloats`, so there is nothing to
exclude. The packaging script still fails if a path containing `multifloats`
is in the archive. That check is a backstop; if it fires, an install rule has
started installing multifloats again.

`consume-tarball.sh` supplies multifloats the way a consumer does: built from
the checkout the build fetched, installed into its own prefix, next to the
unpacked tarball on `CMAKE_PREFIX_PATH`. It checks:

| Leg | multifloats on `CMAKE_PREFIX_PATH` | Expected |
|---|---|---|
| 1 | the pinned release | every project under `example/` builds and runs; `mw` targets exist. |
| 2 | none | both packages are found, `ey`/`qx` link and run, `mw` targets absent, STATUS line names multifloats. |
| 3 | a copy relabelled older (release, then CMake package version) | same as leg 2. |
| 4 | a copy relabelled newer | `mw` targets exist. |

Legs 2–4 use `.github/scripts/consume-probe/`, a consumer that asserts which
targets exist. Legs 3 and 4 relabel the same binaries: they test the version
comparison in the installed Configs, not a real older or newer multifloats.

To run both locally against a build tree:

```bash
cmake --install build --prefix /tmp/epblas-install
.github/scripts/package-tarball.sh /tmp/epblas-install /tmp/epblas.tar.gz
CC=gcc-15 CXX=g++-15 FC=gfortran-15 .github/scripts/consume-tarball.sh \
    /tmp/epblas.tar.gz build/_deps/multifloats_fetch-src /tmp/epblas-consume
```

## CI / workflows

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` (CI fuzz) | push to `main`/`develop`, PRs | package + consume the tarball, then the fuzz gate, across gcc/gfortran-12 & -15 and the seed rotation. |
| `release.yml` (Release Libraries) | push of a `v*` tag (or `workflow_dispatch`) | build + test-slot + publish tarballs. |

Both jobs carry `timeout-minutes` guards so a stalled runner fails fast instead
of spinning to GitHub's 6 h default. Watch a run:

```bash
gh run watch                              # the most recent run
gh run list --workflow=release.yml        # release history
```

If a run hangs on the ctest step with no local repro on either compiler,
suspect transient CI infra (not code): cancel and re-run before investigating.
