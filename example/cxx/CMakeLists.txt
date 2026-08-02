# Standalone example: build against an INSTALLED epblas-parallel from a
# project that has CXX enabled and links the multifloats overlay.
#
#   cmake -S example/cxx -B build-example-cxx \
#         -DCMAKE_PREFIX_PATH=/path/to/install
#   cmake --build build-example-cxx
#   ./build-example-cxx/mwscale
#
# Third separate project alongside ../ (C) and ../fortran/ (Fortran), for the
# same reason they are separate from each other: the whole content of each test
# is the language set in project(). This one is the only consumer that links
# ::mwblas — i.e. the only one that reaches epblas-parallelCxxTargets.cmake at
# all — and a package can pass the other two while its C++ export set is broken
# or missing entirely.
#
# Note that CXX here is not a requirement of ::mwblas; the overlay links from a
# plain C or Fortran driver too (it names its own C++ runtime, and the Config
# forwards OpenMP::OpenMP_CXX off whatever language the consumer does have).
# CXX is enabled because SOME consumer has to exercise the shape where the C++
# half resolves natively rather than by forwarding.
#
# It also pins the softened dependency resolution: everything C++ in the Config
# is resolved with find_package(QUIET), so if multifloats were unusable here the
# expected outcome is a STATUS line and an unavailable ::mwblas, never a failed
# find_package that takes ::eyblas down with it. Linking both targets below is
# deliberate — it is what makes that regression visible.
cmake_minimum_required(VERSION 3.25)
project(epblas-parallel-example-cxx LANGUAGES C CXX)

find_package(epblas-parallel REQUIRED)

add_executable(mwscale mwscale.c)
target_link_libraries(mwscale PRIVATE
    epblas-parallel::mwblas
    epblas-parallel::eyblas
)
