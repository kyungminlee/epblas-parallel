# EpblasInstall.cmake — install rules + package export for both packages.
#
# Straight-line module, include()d from the root CMakeLists.txt at the point
# the section used to sit. include() does not open a new scope or move
# CMAKE_CURRENT_SOURCE_DIR, so this is the section verbatim: the same
# directory-scope variables it reads (EPBLAS_PARALLEL_BUILT_TARGETS,
# EPBLAS_PARALLEL_PREFIX_*, PROJECT_VERSION) and the same relative paths into
# the source tree still resolve. Extracted because the root file was a
# seven-concern hub and this was a third of it.

# Target and library file names follow the eplinalg convention
# (v0.8.0):
#   * type prefix is the real+complex pair, and target name = file
#     name — `eyblas_parallel` builds `libeyblas_parallel.a`,
#     exported as `epblas-parallel::eyblas_parallel` (cf. eplinalg's
#     `eplinalg::eyblas` / `libeyblas-gfortran-15.a`).
#   * NO compiler tag — a name carries only the tags of toolchains
#     that compile into the binary, and every archive here is pure
#     C/C++ (cf. eplinalg's `libeypblas.a`, `libmultifloats.a`). The
#     overlays implement the gfortran BLAS ABI but contain no
#     Fortran-compiled objects. The Targets exports are likewise
#     untagged (`epblas-parallelTargets.cmake`).
#
# Builds two packages out of one configure:
#   epblas-parallel — composite INTERFACEs + raw overlay archives
#   epblas-openblas — raw openblas-derived reference archives
# Excludes the `_migrated` IMPORTED archives from both — they're
# build-tree-only (test consumption), never installed.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Public version header, generated from the VERSION file via PROJECT_VERSION.
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/include/epblas-parallel/version.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/epblas-parallel/version.h
    @ONLY)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/epblas-parallel/version.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/epblas-parallel)

# User-facing documentation ships with every install (and therefore every
# release tarball): the top-level project docs plus the Markdown user guide.
# Rendered HTML (Sphinx + Doxygen, built by ./doc/build.sh) is published to
# GitHub Pages by .github/workflows/docs.yml, not an install component.
install(FILES README.md LICENSE CHANGELOG.md
    DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(DIRECTORY doc/user/
    DESTINATION ${CMAKE_INSTALL_DOCDIR}/user
    FILES_MATCHING PATTERN "*.md")

# Two export sets, split on the C / C++ line. The mw overlay's targets
# reference OpenMP::OpenMP_CXX and multifloats::multifloats; a Targets file
# whose referenced imported targets are missing sets <pkg>_FOUND to FALSE,
# which would take the ENTIRE package down for a C-only consumer that wanted
# nothing but eyblas. Keeping mw in its own Targets file lets the Config
# include it only when the consumer has CXX enabled, and leave the C half
# fully functional otherwise.
set(_epblas_parallel_install_targets "")
set(_epblas_parallel_cxx_install_targets "")
set(_epblas_openblas_install_targets "")
set(_epblas_openblas_cxx_install_targets "")
foreach(_target IN LISTS EPBLAS_PARALLEL_BUILT_TARGETS)
    set(_prefix "${EPBLAS_PARALLEL_PREFIX_${_target}}")
    foreach(_t ${_prefix}blas_parallel ${_prefix}blas ${_prefix}blas_shared)  # raw + composite + shared
        if(TARGET ${_t})
            if(_target STREQUAL "multifloats")
                list(APPEND _epblas_parallel_cxx_install_targets ${_t})
            else()
                list(APPEND _epblas_parallel_install_targets ${_t})
            endif()
        endif()
    endforeach()
    if(TARGET ${_prefix}blas_openblas)
        if(_target STREQUAL "multifloats")
            list(APPEND _epblas_openblas_cxx_install_targets ${_prefix}blas_openblas)
        else()
            list(APPEND _epblas_openblas_install_targets ${_prefix}blas_openblas)
        endif()
    endif()
endforeach()

if(_epblas_parallel_install_targets OR _epblas_parallel_cxx_install_targets)
    # INCLUDES DESTINATION puts ${prefix}/include on the exported targets'
    # INTERFACE_INCLUDE_DIRECTORIES. Without it the installed version.h
    # (above) is on disk but unreachable — `#include
    # <epblas-parallel/version.h>` fails for every consumer of the install
    # tree, which in-tree tests never notice because they include straight
    # from the build tree.
    if(_epblas_parallel_install_targets)
        install(TARGETS ${_epblas_parallel_install_targets}
            EXPORT epblas-parallelTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        install(EXPORT epblas-parallelTargets
            FILE epblas-parallelTargets.cmake
            NAMESPACE epblas-parallel::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-parallel
        )
    endif()

    # Which half of the generated Config's dependency resolution applies.
    # OpenMP C is unconditional there; everything C++ (OpenMP CXX plus
    # multifloats, plus the separate Targets file below) is gated on this
    # flag AND on the consumer having CXX enabled, because only the mw
    # overlay needs any of it. See the comment block at the top of
    # cmake/epblas-parallelConfig.cmake.in.
    #
    # The Config resolves multifloats itself, softly (find_package(QUIET)), so
    # a missing or too-old one degrades to "mw unavailable" rather than
    # failing the package outright. "Too old" is measured against the two
    # EPBLAS_MULTIFLOATS_*_VERSION values the root CMakeLists.txt recorded
    # from the multifloats this build compiled against; the template
    # substitutes them directly. multifloats is not installed by this project
    # — nothing below, and nothing anywhere else, has an install rule for it.
    set(EPBLAS_PARALLEL_REQUIRES_CXX FALSE)
    if(_epblas_parallel_cxx_install_targets)
        set(EPBLAS_PARALLEL_REQUIRES_CXX TRUE)
        install(TARGETS ${_epblas_parallel_cxx_install_targets}
            EXPORT epblas-parallelCxxTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        install(EXPORT epblas-parallelCxxTargets
            FILE epblas-parallelCxxTargets.cmake
            NAMESPACE epblas-parallel::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-parallel
        )
    endif()

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/epblas-parallelConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-parallelConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-parallel
    )

    # Without this file the package has no version as far as CMake is
    # concerned — only as a C macro in the generated version.h — and
    # `find_package(epblas-parallel 0.16)` is rejected against a perfectly good
    # install tree ("version: unknown"), for *any* version argument. Only the
    # bare version-less form works.
    #
    # SameMinorVersion, not the more common SameMajorVersion, because this
    # project is on 0.x and doc/dev/release.md defines minor as the
    # feature/breaking axis there. SameMajorVersion would call every 0.y
    # interchangeable, which is exactly what that policy says they are not.
    # Revisit at 1.0.0.
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-parallelConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-parallelConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-parallelConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-parallel
    )
endif()

# Same C / C++ export split as epblas-parallel above, for the same reason and
# with the same failure if omitted: the mw reference archive references
# multifloats::multifloats and OpenMP::OpenMP_CXX, and a Targets file with a
# missing imported reference sets epblas-openblas_FOUND to FALSE for the whole
# package. This one is the A/B reference, so its typical consumer is a
# benchmark harness that wants one precision — exactly the case that must not
# be dragged into C++.
if(_epblas_openblas_install_targets OR _epblas_openblas_cxx_install_targets)
    if(_epblas_openblas_install_targets)
        # INCLUDES DESTINATION for the same reason as the epblas-parallel
        # block: version.h installs unconditionally, but only targets that
        # carry the include dir make `#include <epblas-parallel/version.h>`
        # resolve from the install tree. Omitting it here meant an
        # epblas-openblas-only consumer — the whole point of shipping this
        # package separately — could not reach the one public header.
        install(TARGETS ${_epblas_openblas_install_targets}
            EXPORT epblas-openblasTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        install(EXPORT epblas-openblasTargets
            FILE epblas-openblasTargets.cmake
            NAMESPACE epblas-openblas::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-openblas
        )
    endif()

    # multifloats is resolved softly by the Config, against the same
    # built-against minimum — see the epblas-parallel block above.
    set(EPBLAS_OPENBLAS_REQUIRES_CXX FALSE)
    if(_epblas_openblas_cxx_install_targets)
        set(EPBLAS_OPENBLAS_REQUIRES_CXX TRUE)
        install(TARGETS ${_epblas_openblas_cxx_install_targets}
            EXPORT epblas-openblasCxxTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        )
        install(EXPORT epblas-openblasCxxTargets
            FILE epblas-openblasCxxTargets.cmake
            NAMESPACE epblas-openblas::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-openblas
        )
    endif()

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/epblas-openblasConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-openblasConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-openblas
    )

    # Same version file for the same reason as epblas-parallel above. Both
    # packages come out of this one configure and share PROJECT_VERSION, so
    # they version together.
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-openblasConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion
    )
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-openblasConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/epblas-openblasConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/epblas-openblas
    )
endif()
