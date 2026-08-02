# Standalone example: build against an INSTALLED epblas-openblas.
#
#   cmake -S example/openblas -B build-example-openblas \
#         -DCMAKE_PREFIX_PATH=/path/to/install
#   cmake --build build-example-openblas
#   ./build-example-openblas/refscale
#
# Fourth separate project alongside ../ (C), ../fortran/ (Fortran) and ../cxx/
# (C + CXX), and the first that consumes the OTHER package this repo installs.
# epblas-openblas has its own Config, its own two export sets and its own
# ConfigVersion file; they are a near-copy of epblas-parallel's, which is
# exactly why they need their own consumer — a copy is where a fix lands in one
# file and not the other, and no amount of testing epblas-parallel notices.
#
# LANGUAGES C for the same reason ../ is: ::mwblas is C++ inside (multifloats,
# the C++ runtime, libm) and this checks that consuming it needs none of that
# from the consumer. C also drives the Config's OpenMP forwarding, since the
# exported targets name OpenMP::OpenMP_C and only an enabled language can
# produce it.
#
# It links ::eyblas too, so a regression that takes the C++ half from soft
# ("mw unavailable", STATUS) back to hard (find_package fails) is visible as a
# failure on both targets rather than a quietly missing one.
#
# Note this project must NOT link epblas-parallel: the reference archives
# export the same Fortran-ABI symbols as the overlays, which is what makes them
# swappable in a benchmark and what stops them from sharing a link line.
cmake_minimum_required(VERSION 3.25)
project(epblas-openblas-example LANGUAGES C)

# Passed through to find_package() below. Empty by default so the example
# stays buildable against any install; CI fills it from the repo's VERSION
# file, which is what actually exercises epblas-openblasConfigVersion.cmake --
# without a version request, find_package() never reads that file and its
# absence would go unnoticed. It is a variable rather than a literal because
# the file is written with COMPATIBILITY SameMinorVersion: any version
# hardcoded here stops matching at the next minor bump.
set(EPBLAS_OPENBLAS_REQUIRED_VERSION "" CACHE STRING
    "Version to request from find_package(epblas-openblas); empty = no request")

find_package(epblas-openblas ${EPBLAS_OPENBLAS_REQUIRED_VERSION} REQUIRED)

add_executable(refscale refscale.c)
target_link_libraries(refscale PRIVATE
    epblas-openblas::eyblas
    epblas-openblas::mwblas
)
