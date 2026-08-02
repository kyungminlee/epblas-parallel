# Standalone example: build against an INSTALLED epblas-parallel from a
# Fortran-only project.
#
#   cmake -S example/fortran -B build-example-fortran \
#         -DCMAKE_PREFIX_PATH=/path/to/install
#   cmake --build build-example-fortran
#   ./build-example-fortran/fscale
#
# This is a SEPARATE project from ../CMakeLists.txt on purpose, and the two are
# not merged: the point of each is the exact language set in project(). The C
# one proves a consumer with no CXX can still use the ey/qx overlays; this one
# proves a consumer with neither C nor CXX can — which is the shape
# doc/user/usage.md documents as the primary way to consume this package, and
# which the exported targets' OpenMP::OpenMP_C reference silently broke until
# the Config learned to satisfy it from whatever language the consumer does
# have. Enabling both languages here would test neither.
#
# ::mwblas is on the link line for the same kind of reason: it is C++ inside,
# and the gfortran driver supplies no C++ runtime, so this is what checks that
# the package names its own. Needs multifloats >= v0.11.1 (see
# MULTIFLOATS_GIT_TAG in the top-level CMakeLists.txt).
cmake_minimum_required(VERSION 3.25)
project(epblas-parallel-example-fortran LANGUAGES Fortran)

find_package(epblas-parallel REQUIRED)

add_executable(fscale scale.f90)
target_link_libraries(fscale PRIVATE
    epblas-parallel::eyblas
    epblas-parallel::mwblas
)
