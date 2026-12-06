#!/usr/bin/env bash
# consume-tarball.sh — unpack a tarball made by package-tarball.sh and use it
# the way a downstream project would.
#
#   CC=gcc-15 CXX=g++-15 FC=gfortran-15 \
#   consume-tarball.sh <tarball.tar.gz> <multifloats-source-dir> <work-dir>
#
# Nothing here reads the build tree or the install tree the tarball was made
# from: the package under test is the unpacked tarball and nothing else, which
# is the thing a release publishes.
#
# The tarball does not contain multifloats (it is an external dependency and
# `cmake --install` does not install it), so this script supplies it the way a
# consumer has to: built and installed on its own, into its own prefix, and put
# on CMAKE_PREFIX_PATH beside the unpacked tarball. <multifloats-source-dir> is
# a multifloats checkout; CI passes the one the build already fetched
# (build/_deps/multifloats_fetch-src), so it is the pinned MULTIFLOATS_GIT_TAG.
# multifloats's own build needs a C++ and a Fortran compiler and fypp.
#
# What is checked, in order:
#
#   1. with multifloats    Every project under example/ configures, builds and
#                          runs, and so does the probe with EXPECT_MW=ON. All
#                          four examples link ::mwblas.
#   2. without multifloats The probe with EXPECT_MW=OFF: both find_package()
#                          calls succeed, the ey/qx targets link and run, the
#                          mw targets do not exist, and the Config says why.
#   3. older multifloats   A copy of the multifloats prefix relabelled as an
#                          older release, and another relabelled as an older
#                          CMake package version. Each must be turned down the
#                          same soft way as (2).
#   4. newer multifloats   A copy relabelled as newer on both axes must be
#                          accepted: the floor is a minimum, not a pin.
#
# (3) and (4) relabel the same binaries; they test the version comparison in
# the installed Configs, not compatibility with a real other release.
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: CC=.. CXX=.. FC=.. $0 <tarball.tar.gz> <multifloats-source-dir> <work-dir>" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
tarball=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
mf_src=$(cd "$2" && pwd)
work=$3

: "${CC:=gcc}" "${CXX:=g++}" "${FC:=gfortran}"
jobs=$(nproc)

# Only the prefixes named below may supply packages.
unset CMAKE_PREFIX_PATH multifloats_DIR multifloats_ROOT

if [ -e "${work}" ] && [ -n "$(ls -A "${work}")" ]; then
    echo "::error::work dir ${work} is not empty" >&2
    exit 1
fi
mkdir -p "${work}"
work=$(cd "${work}" && pwd)

step() { echo; echo "== $* =="; }

# ── The package under test: the unpacked tarball ─────────────────────
step "unpack $(basename "${tarball}")"
prefix=${work}/prefix
mkdir "${prefix}"
tar -xzf "${tarball}" -C "${prefix}"
if found=$(find "${prefix}" -iname '*multifloats*' | grep .); then
    echo "::error::the unpacked tarball contains multifloats files:" >&2
    echo "${found}" >&2
    exit 1
fi

# ── multifloats, installed separately ────────────────────────────────
step "build and install multifloats from ${mf_src} into its own prefix"
mf=${work}/multifloats
cmake -S "${mf_src}" -B "${work}/multifloats-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DCMAKE_Fortran_COMPILER="${FC}" \
    -DBUILD_TESTING=OFF > "${work}/multifloats-configure.log"
cmake --build "${work}/multifloats-build" -j"${jobs}" > "${work}/multifloats-build.log"
cmake --install "${work}/multifloats-build" --prefix "${mf}" > "${work}/multifloats-install.log"

mf_header=${mf}/include/multifloats/version.h
mf_cvf=${mf}/lib/cmake/multifloats/multifloatsConfigVersion.cmake
mf_release=$(sed -n 's/^#define MULTIFLOATS_VERSION_STRING "\(.*\)"$/\1/p' "${mf_header}")
mf_package=$(sed -n 's/^set(PACKAGE_VERSION "\(.*\)")$/\1/p' "${mf_cvf}")
if [ -z "${mf_release}" ] || [ -z "${mf_package}" ]; then
    echo "::error::cannot read the multifloats versions from ${mf_header} and ${mf_cvf}" >&2
    exit 1
fi
echo "multifloats release ${mf_release}, CMake package version ${mf_package}"

# relabel <name> <release> <package>: a copy of the multifloats prefix that
# claims the given versions. The archives and headers are the same files.
relabel() {
    local dst=${work}/$1
    cp -a "${mf}" "${dst}"
    sed -i "s/^#define MULTIFLOATS_VERSION_STRING .*/#define MULTIFLOATS_VERSION_STRING \"$2\"/" \
        "${dst}/include/multifloats/version.h"
    sed -i "s/\"${mf_package//./\\.}\"/\"$3\"/g" \
        "${dst}/lib/cmake/multifloats/multifloatsConfigVersion.cmake"
    grep -q "MULTIFLOATS_VERSION_STRING \"$2\"" "${dst}/include/multifloats/version.h"
    grep -q "^set(PACKAGE_VERSION \"$3\")" "${dst}/lib/cmake/multifloats/multifloatsConfigVersion.cmake"
}

# probe <name> <ON|OFF> [<multifloats-prefix>]: configure, build and run the
# probe against the unpacked tarball plus, optionally, one multifloats prefix.
# The configure log is kept in ${work}/<name>.log for the caller to inspect.
probe() {
    local name=$1 expect=$2 path=${prefix}
    if [ "$#" -ge 3 ]; then path="${path};$3"; fi
    cmake -S "${repo}/.github/scripts/consume-probe" -B "${work}/${name}" \
        -DCMAKE_C_COMPILER="${CC}" \
        -DEXPECT_MW="${expect}" \
        -DCMAKE_PREFIX_PATH="${path}" 2>&1 | tee "${work}/${name}.log"
    cmake --build "${work}/${name}" -j"${jobs}"
    "${work}/${name}/probe-epblas-parallel"
    "${work}/${name}/probe-epblas-openblas"
}

# said <name> <text>: the probe's configure log must contain <text>, once per
# package. Soft degrade is only useful if it tells the consumer what is wrong.
said() {
    local n
    n=$(grep -cF -- "$2" "${work}/$1.log" || true)
    if [ "${n}" -ne 2 ]; then
        echo "::error::$1: expected both Configs to report '$2', ${n} did" >&2
        exit 1
    fi
}

# ── 1. with multifloats ──────────────────────────────────────────────
version=$(cat "${repo}/VERSION")
with="${prefix};${mf}"

step "1. with multifloats: example/ (C)"
cmake -S "${repo}/example" -B "${work}/example" \
    -DCMAKE_C_COMPILER="${CC}" \
    -DEPBLAS_PARALLEL_REQUIRED_VERSION="${version}" \
    -DCMAKE_PREFIX_PATH="${with}"
cmake --build "${work}/example" -j"${jobs}"
"${work}/example/scale"

step "1. with multifloats: example/fortran (Fortran)"
cmake -S "${repo}/example/fortran" -B "${work}/example-fortran" \
    -DCMAKE_Fortran_COMPILER="${FC}" \
    -DCMAKE_PREFIX_PATH="${with}"
cmake --build "${work}/example-fortran" -j"${jobs}"
"${work}/example-fortran/fscale"

step "1. with multifloats: example/cxx (C CXX)"
cmake -S "${repo}/example/cxx" -B "${work}/example-cxx" \
    -DCMAKE_C_COMPILER="${CC}" \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DCMAKE_PREFIX_PATH="${with}"
cmake --build "${work}/example-cxx" -j"${jobs}"
"${work}/example-cxx/mwscale"

step "1. with multifloats: example/openblas (C)"
cmake -S "${repo}/example/openblas" -B "${work}/example-openblas" \
    -DCMAKE_C_COMPILER="${CC}" \
    -DEPBLAS_OPENBLAS_REQUIRED_VERSION="${version}" \
    -DCMAKE_PREFIX_PATH="${with}"
cmake --build "${work}/example-openblas" -j"${jobs}"
"${work}/example-openblas/refscale"

# A project under example/ that is not built above would be an untested one.
examples=$(find "${repo}/example/" -name CMakeLists.txt | wc -l)
if [ "${examples}" -ne 4 ]; then
    echo "::error::example/ has ${examples} projects and this script builds 4 - add the new one here" >&2
    exit 1
fi

step "1. with multifloats: probe expects mw"
probe probe-with ON "${mf}"

# ── 2. without multifloats ───────────────────────────────────────────
step "2. without multifloats: probe expects ey/qx only"
probe probe-without OFF
said probe-without "could not resolve: multifloats."

# ── 3. older multifloats ─────────────────────────────────────────────
step "3. multifloats relabelled as an older release (0.0.1): probe expects ey/qx only"
relabel multifloats-older-release 0.0.1 "${mf_package}"
probe probe-older-release OFF "${work}/multifloats-older-release"
said probe-older-release "multifloats >= ${mf_release} (the one at"
said probe-older-release "is 0.0.1)"

step "3. multifloats relabelled as an older CMake package version (0.0.0): probe expects ey/qx only"
relabel multifloats-older-package "${mf_release}" 0.0.0
probe probe-older-package OFF "${work}/multifloats-older-package"
said probe-older-package "candidate seen and not accepted: 0.0.0"

# ── 4. newer multifloats ─────────────────────────────────────────────
# Next minor on both axes. The package version stays inside its major on
# purpose: multifloats declares SameMajorVersion, so a different major is its
# own statement of incompatibility, not something this project's floor decides.
IFS=. read -r r_major r_minor _ <<<"${mf_release}"
IFS=. read -r p_major p_minor _ <<<"${mf_package}"
newer_release="${r_major}.$((r_minor + 1)).0"
newer_package="${p_major}.$((p_minor + 1)).0"
step "4. multifloats relabelled as newer (${newer_release}, package ${newer_package}): probe expects mw"
relabel multifloats-newer "${newer_release}" "${newer_package}"
probe probe-newer ON "${work}/multifloats-newer"

step "consume-tarball: all checks passed"
