# Consumer probe used by ../consume-tarball.sh. Not an example: the projects
# under example/ show how to use the package and all of them link ::mwblas, so
# none of them can configure when multifloats is absent. This one states what
# it expects and fails the configure step if the package disagrees.
#
#   -DEXPECT_MW=OFF  multifloats is missing or older than the package was
#                    built against. Both find_package() calls must still
#                    succeed, the ey/qx targets must exist and link, and the
#                    mw targets must not exist.
#   -DEXPECT_MW=ON   an acceptable multifloats is on CMAKE_PREFIX_PATH. The mw
#                    targets must exist and link as well.
#
# Two executables because the two packages export the same Fortran-ABI symbols
# and cannot share a link line.
cmake_minimum_required(VERSION 3.25)
project(epblas-consume-probe LANGUAGES C)

option(EXPECT_MW "Whether the mw targets are expected to be available" OFF)

# REQUIRED on purpose: an unusable multifloats must not make either package
# unfindable.
find_package(epblas-parallel REQUIRED)
find_package(epblas-openblas REQUIRED)

foreach(_pkg epblas-parallel epblas-openblas)
    foreach(_tgt eyblas qxblas)
        if(NOT TARGET ${_pkg}::${_tgt})
            message(FATAL_ERROR "probe: ${_pkg}::${_tgt} is missing")
        endif()
    endforeach()
    if(EXPECT_MW AND NOT TARGET ${_pkg}::mwblas)
        message(FATAL_ERROR
            "probe: ${_pkg}::mwblas is missing, and this multifloats should have been accepted")
    elseif(NOT EXPECT_MW AND TARGET ${_pkg}::mwblas)
        message(FATAL_ERROR
            "probe: ${_pkg}::mwblas exists, and this multifloats should not have been accepted")
    endif()

    add_executable(probe-${_pkg} probe.c)
    target_link_libraries(probe-${_pkg} PRIVATE ${_pkg}::eyblas ${_pkg}::qxblas)
    if(EXPECT_MW)
        target_link_libraries(probe-${_pkg} PRIVATE ${_pkg}::mwblas)
        target_compile_definitions(probe-${_pkg} PRIVATE PROBE_MW)
    endif()
endforeach()

message(STATUS "probe: mw targets available: ${EXPECT_MW} (as expected)")
