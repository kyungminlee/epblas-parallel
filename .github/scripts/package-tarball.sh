#!/usr/bin/env bash
# package-tarball.sh — turn an install tree into a release tarball.
#
#   package-tarball.sh <install-tree> <tarball.tar.gz>
#
# The one place a tarball of this project is made. release.yml calls it for
# every per-compiler archive and for the combined one, and ci.yml calls it on
# every push before consuming the result (consume-tarball.sh), so the tarball a
# release publishes is built by the same commands CI has already unpacked and
# linked against. It used to be built by a `tar` invocation written inline in
# release.yml, which ran only at tag time and whose output nothing consumed.
#
# The tree is archived as it is: no --exclude list. multifloats is an external
# dependency, `cmake --install` does not install it (see the multifloats block
# in the top-level CMakeLists.txt), and so there is nothing to filter out. The
# check below is the backstop for that, not the mechanism: it fails the build
# if a path naming multifloats is in the archive, whatever put it there. None
# of this project's own files match — its multifloats-precision archives are
# called libmwblas_*.
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <install-tree> <tarball.tar.gz>" >&2
    exit 2
fi
tree=$1
tarball=$2

# An empty or misplaced tree would archive without complaint and pass the leak
# check vacuously.
for pkg in epblas-parallel epblas-openblas; do
    if [ ! -f "${tree}/lib/cmake/${pkg}/${pkg}Config.cmake" ]; then
        echo "::error::${tree} is not an install tree of this project: no lib/cmake/${pkg}/${pkg}Config.cmake" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "${tarball}")"
tarball=$(cd "$(dirname "${tarball}")" && pwd)/$(basename "${tarball}")

(cd "${tree}" && tar -czf "${tarball}" .)

listing=$(tar -tzf "${tarball}")
if leaked=$(grep -i multifloats <<<"${listing}"); then
    echo "::error::multifloats files are in $(basename "${tarball}") - the install tree must not contain them:" >&2
    echo "${leaked}" >&2
    rm -f "${tarball}"
    exit 1
fi

echo "packaged $(grep -vc '/$' <<<"${listing}") files into ${tarball}"
