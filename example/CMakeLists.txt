# Standalone example: build against an INSTALLED epblas-parallel.
#
#   cmake -S example -B build-example \
#         -DCMAKE_PREFIX_PATH=/path/to/install
#   cmake --build build-example
#   ./build-example/scale
#
# It is deliberately NOT wired into the top-level build (it consumes the
# installed package, not the in-tree targets).
#
# LANGUAGES C, linking ::mwblas: the mw overlay is C++ inside but exports the
# same Fortran-callable BLAS ABI as the others and names its own C++ runtime,
# so enabling CXX is not part of its contract. That is the whole reason this
# target is on the link line — nothing else in the repo checks it from a
# consumer with no CXX. It needs multifloats >= v0.11.1 on the other side (see
# MULTIFLOATS_GIT_TAG in the top-level CMakeLists.txt); against an older one
# the package degrades to a STATUS line and this configure step fails on the
# missing target, which is the intended signal rather than a silent skip.
cmake_minimum_required(VERSION 3.25)
project(epblas-parallel-example LANGUAGES C)

find_package(epblas-parallel REQUIRED)

add_executable(scale scale.c)
target_link_libraries(scale PRIVATE
    epblas-parallel::eyblas
    epblas-parallel::mwblas
)
