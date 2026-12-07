# epblas-parallel — hand-written extended-precision BLAS overlays.
#
# Production build needs no `eplinalg` install: every target whose
# `src/epblas-parallel/<target>/` directory exists builds its overlay
# archive + INTERFACE composite. `eplinalg` is only a test/bench
# dependency, gated below before `add_subdirectory(test)`.
#
# Repo ships two CMake packages:
#   * epblas-parallel — production parallel overlay + overlay-equipped
#                       composite (`epblas-parallel::{ey,qx,mw}blas`)
#   * epblas-openblas — OpenBLAS-derived reference archive used for A/B
#                       comparisons (`epblas-openblas::{ey,qx,mw}blas`)

cmake_minimum_required(VERSION 3.25)

# Single source of truth for the version: the top-level VERSION file.
# Bumping a release is a one-line edit there (see doc/dev/release.md); CMake,
# the installed package config, and include/epblas-parallel/version.h.in all
# read from PROJECT_VERSION so they never drift.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" EPBLAS_PARALLEL_VERSION
    LIMIT_COUNT 1 REGEX "^[0-9]+\\.[0-9]+\\.[0-9]+")

project(epblas-parallel
    VERSION ${EPBLAS_PARALLEL_VERSION}
    LANGUAGES C CXX Fortran)

# Fortran is enabled at project() time (not behind BUILD_TESTING) so the
# test suite's later find_package(<prefix>blas) calls — which derive a
# compiler tag from CMAKE_Fortran_COMPILER_ID — work uniformly. With
# Fortran inactive that tag is empty and the discovery probe silently
# fails.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
message(STATUS "epblas-parallel: Fortran compiler = "
               "${CMAKE_Fortran_COMPILER_ID} ${CMAKE_Fortran_COMPILER_VERSION}")

# Shared helpers for the six per-kind archive CMakeLists
# (epblas_add_kind_archive / epblas_kernel_routines).
include(EpblasKindHelpers)

# ── C++ runtime for the mw overlays ───────────────────────────────────
# The mw (multifloats) overlays are compiled C++, and their objects reference
# the C++ runtime directly: static-local guards (__cxa_guard_acquire, from the
# runtime AVX2/FMA dispatch) and __gxx_personality_v0. The C++ and Fortran
# linker drivers add that runtime implicitly; the C driver adds nothing, so a
# `project(... LANGUAGES C)` consumer linking mwblas fails on symbols it has no
# way to attribute — it cannot repair the link without knowing which C++
# runtime this archive was built against. That makes it a defect in the
# package, not in the consumer, so the runtime is named in the exported link
# interface.
#
# Read out of CMAKE_CXX_IMPLICIT_LINK_LIBRARIES rather than hard-coded to
# `stdc++`, so a libc++ toolchain exports `c++` (+ `c++abi`). Naming the
# PRODUCER's runtime is right even for a consumer whose own C++ compiler would
# pick the other one — these objects were compiled against this one.
#
# (`m` is handled separately and per-overlay; all three need it, not just mw.)
set(EPBLAS_CXX_RUNTIME_LIBRARIES "")
foreach(_epblas_implicit_lib IN LISTS CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
    if(_epblas_implicit_lib MATCHES "^(stdc\\+\\+|c\\+\\+|c\\+\\+abi|supc\\+\\+)$")
        list(APPEND EPBLAS_CXX_RUNTIME_LIBRARIES "${_epblas_implicit_lib}")
    endif()
endforeach()
unset(_epblas_implicit_lib)
message(STATUS "epblas-parallel: C++ runtime for the mw overlays = "
               "${EPBLAS_CXX_RUNTIME_LIBRARIES}")

# ── Position-independent code / shared-library output ─────────────────
# The overlay + reference archives are STATIC. Compiling them PIC is what
# lets a consumer wrap the archive in `--whole-archive` and link it into a
# shared object. The one thing that otherwise blocks that link is the
# persistent per-thread pack arenas (`static __thread g_pack`, from the
# pack-arena rollout): without PIC the compiler picks the local-exec TLS
# model (R_X86_64_TPOFF32), legal only inside an executable, so `-shared`
# fails with "local-exec is incompatible with -shared". PIC moves those
# file-local TLS vars to the local-dynamic model, which is shared-object-
# and dlopen-safe.
#
# Kept ON by default at negligible cost: on x86-64 the small code model
# already emits RIP-relative addressing (the static archives carry zero
# absolute R_X86_64_32/32S relocations either way), so hot-loop codegen is
# unchanged, and the pack-arena TLS handle is fetched O(1) per BLAS call —
# never per element. Set -DEPBLAS_POSITION_INDEPENDENT_CODE=OFF for a
# strictly executable-only static build.
option(EPBLAS_POSITION_INDEPENDENT_CODE
    "Compile overlay/reference archives position-independent (-fPIC)" ON)
if(EPBLAS_POSITION_INDEPENDENT_CODE)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Optional shared (.so) overlay libraries. Each is built by wrapping the
# STATIC overlay archive in `--whole-archive` so every Fortran-callable
# symbol is exported (Linux default visibility). Requires PIC — forced ON
# below when enabled. OFF by default so the installed/benchmarked
# artifacts remain the tuned static archives.
option(EPBLAS_BUILD_SHARED
    "Also build shared (.so) overlay libraries from the static archives" OFF)
if(EPBLAS_BUILD_SHARED AND NOT CMAKE_POSITION_INDEPENDENT_CODE)
    message(STATUS "epblas: EPBLAS_BUILD_SHARED=ON forces position-independent code")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Baked-in (target, prefix) table. Adding a fourth target is a
# coordinated change touching both repos.
#
# PREFIX (the real+complex routine-letter pair) names our CMake targets
# AND archive files, following eplinalg's v0.8.0 convention where
# package, target, and file name agree (`eyblas`, `eplinalg::eyblas`,
# `libeyblas-gfortran-15.a`). The eplinalg baseline pin (>= v0.8.0,
# currently v0.19.0) uses the same two-letter names, so the one PREFIX
# table also names the baseline packages/targets we consume
# (`find_package(eyblas)`, `eplinalg::eyblas`).
set(EPBLAS_PARALLEL_KNOWN_TARGETS kind10 kind16 multifloats)
set(EPBLAS_PARALLEL_PREFIX_kind10       ey)
set(EPBLAS_PARALLEL_PREFIX_kind16       qx)
set(EPBLAS_PARALLEL_PREFIX_multifloats  mw)

# Production discovery: a target builds iff its src dir exists. The
# eplinalg per-target package is only checked later, before the test
# subdirs (see EPBLAS_PARALLEL_TESTABLE_TARGETS below).
option(EPBLAS_PARALLEL_BUILD_multifloats
    "Build the multifloats overlay target (pulls multifloats via FetchContent; it is built, never installed)" ON)
set(EPBLAS_PARALLEL_BUILT_TARGETS "")
foreach(_target IN LISTS EPBLAS_PARALLEL_KNOWN_TARGETS)
    if("${_target}" STREQUAL "multifloats" AND NOT EPBLAS_PARALLEL_BUILD_multifloats)
        message(STATUS "epblas-parallel: multifloats target disabled via "
                       "-DEPBLAS_PARALLEL_BUILD_multifloats=OFF — skipping")
        continue()
    endif()
    if(IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/src/epblas-parallel/${_target})
        message(STATUS "epblas-parallel: building target ${_target}")
        list(APPEND EPBLAS_PARALLEL_BUILT_TARGETS ${_target})
    else()
        message(STATUS "epblas-parallel: no src/epblas-parallel/${_target}/ — skipping")
    endif()
endforeach()

if(NOT EPBLAS_PARALLEL_BUILT_TARGETS)
    message(WARNING
        "epblas-parallel: no per-target kernel sets present under "
        "src/epblas-parallel/ — configuring an empty build.")
    return()
endif()

# multifloats is the upstream double-double library; the parallel
# overlay for the multifloats target compiles its C++ kernels against
# the `multifloats` target.
#
# Two paths into the build, picked by EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS:
#
#   OFF (default) — fetch + build from source. Either point
#     -DMULTIFLOATS_DIR at a local checkout, or fall through to
#     FetchContent at the pinned tag.
#
#   ON — `find_package(multifloats CONFIG REQUIRED)` consumes an
#     already-installed multifloats. Use this when CI / a host install
#     already provides multifloats and re-fetching it is wasted work.
#
# Neither path installs multifloats. It is an external package with its own
# releases and its own install; `cmake --install` of this project writes this
# project's files and nothing else, so the install tree and the release
# tarballs (packed from it unfiltered) carry no multifloats archive, header or
# CMake package. Whoever consumes the mw targets from an install puts a
# multifloats of their own on CMAKE_PREFIX_PATH; the installed Configs resolve
# it softly, so without one the mw targets are absent and ey/qx still work.
#
# Both paths record which multifloats this build compiled against, for the
# installed Configs to demand as a minimum (cmake/epblas-*Config.cmake.in):
#
#   EPBLAS_MULTIFLOATS_PACKAGE_VERSION — the version multifloats' own
#     ConfigVersion file publishes, i.e. the only one find_package() can
#     compare. That is NOT the release number: multifloats versions its CMake
#     package on the C-ABI axis (`MULTIFLOATS_ABI_VERSION`.0.0, e.g. 2.0.0,
#     COMPATIBILITY SameMajorVersion), so `find_package(multifloats 0.11.1)`
#     would be refused by every multifloats in existence.
#   EPBLAS_MULTIFLOATS_RELEASE_VERSION — the release number (0.13.0), which is
#     the axis a "built against vX, needs >= vX" floor is actually about. The
#     package version cannot express it (the ABI number moves far more rarely
#     than the release number), so the Configs read it from the installed
#     <multifloats/version.h> instead.
option(EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS
    "Consume multifloats via find_package() instead of FetchContent"
    OFF)

# Either one left empty means that half of the floor is not enforced; the
# install still works, so it is a WARNING here rather than an error.
set(EPBLAS_MULTIFLOATS_PACKAGE_VERSION "")
set(EPBLAS_MULTIFLOATS_RELEASE_VERSION "")

# Release version out of an installed or generated <multifloats/version.h>,
# searched for under each directory given. The installed Configs carry the
# same few lines (they run on the consumer's machine and cannot include this).
function(_epblas_multifloats_release_from_header _out)
    set(_release "")
    foreach(_dir IN LISTS ARGN)
        if(EXISTS "${_dir}/multifloats/version.h")
            file(STRINGS "${_dir}/multifloats/version.h" _release
                LIMIT_COUNT 1
                REGEX "^#define[ \t]+MULTIFLOATS_VERSION_STRING[ \t]+\"[0-9]")
            string(REGEX REPLACE "^[^\"]*\"([0-9.]+).*$" "\\1" _release "${_release}")
            break()
        endif()
    endforeach()
    set(${_out} "${_release}" PARENT_SCOPE)
endfunction()

function(_epblas_report_multifloats_versions)
    if(EPBLAS_MULTIFLOATS_PACKAGE_VERSION STREQUAL "" OR
       EPBLAS_MULTIFLOATS_RELEASE_VERSION STREQUAL "")
        message(WARNING
            "epblas-parallel: could not determine the multifloats version this "
            "build compiles against (package version "
            "'${EPBLAS_MULTIFLOATS_PACKAGE_VERSION}', release "
            "'${EPBLAS_MULTIFLOATS_RELEASE_VERSION}'). The installed Configs "
            "will not enforce the empty one as a minimum.")
    else()
        message(STATUS
            "epblas-parallel: built against multifloats "
            "${EPBLAS_MULTIFLOATS_RELEASE_VERSION} (CMake package version "
            "${EPBLAS_MULTIFLOATS_PACKAGE_VERSION}) — the installed Configs "
            "require at least that")
    endif()
endfunction()

# OFF path. Wrapped in a function so the BUILD_TESTING /
# MULTIFLOATS_BUILD_BENCH overrides stay function-scoped — a plain
# directory-scope `set()` would shadow the cache value of BUILD_TESTING
# for the rest of this CMakeLists.txt and silently disable the overlay
# test suite even when the user passed -DBUILD_TESTING=ON.
function(_epblas_add_multifloats_subdir)
    set(BUILD_TESTING OFF)
    set(MULTIFLOATS_BUILD_BENCH OFF)
    if(DEFINED MULTIFLOATS_DIR)
        message(STATUS "epblas-parallel: using local multifloats: ${MULTIFLOATS_DIR}")
        set(_mf_source_dir "${MULTIFLOATS_DIR}")
        add_subdirectory(${MULTIFLOATS_DIR}
            ${CMAKE_CURRENT_BINARY_DIR}/_mf EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        set(MULTIFLOATS_GIT_REPO "https://github.com/kyungminlee/multifloats.git"
            CACHE STRING "Git URL for the multifloats library")
        # >= v0.11.1 is what lets ::mwblas serve a consumer with no CXX
        # enabled: earlier multifloats derives its LTO archive tag from
        # CMAKE_CXX_COMPILER_ID alone, so a LANGUAGES C or LANGUAGES Fortran
        # consumer computes an empty tag and its Config reports no matching
        # build. The package degrades correctly in that case (a STATUS line and
        # no mw), but the target is simply absent. v0.11.1 falls back
        # CXX -> C -> Fortran and exports its own C++ runtime.
        set(MULTIFLOATS_GIT_TAG "v0.13.0"
            CACHE STRING "Git tag/branch/commit for multifloats (>= v0.11.1 for mw without CXX; >= v0.8.1 otherwise)")
        message(STATUS "epblas-parallel: fetching multifloats from ${MULTIFLOATS_GIT_REPO} (${MULTIFLOATS_GIT_TAG})")
        # Both branches must end with multifloats added at
        # ${CMAKE_CURRENT_BINARY_DIR}/_mf and EXCLUDE_FROM_ALL — the version
        # bookkeeping below reads that binary dir by path, and EXCLUDE_FROM_ALL
        # is what keeps multifloats' install rules out of our install.
        #
        # CMake 3.28 gained EXCLUDE_FROM_ALL on FetchContent_Declare, which is
        # what lets FetchContent_MakeAvailable do the whole job. Below that we
        # need the manual Populate + add_subdirectory, but the single-argument
        # FetchContent_Populate is deprecated as of CMake 3.30 (CMP0169) and is
        # slated for removal, so it must not run on a CMake that offers the
        # supported spelling. Declared floor here is 3.25; drop the OLD branch
        # when that moves to >= 3.28.
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
            FetchContent_Declare(multifloats_fetch
                GIT_REPOSITORY ${MULTIFLOATS_GIT_REPO}
                GIT_TAG        ${MULTIFLOATS_GIT_TAG}
                BINARY_DIR     ${CMAKE_CURRENT_BINARY_DIR}/_mf
                EXCLUDE_FROM_ALL
            )
            FetchContent_MakeAvailable(multifloats_fetch)
        else()
            FetchContent_Declare(multifloats_fetch
                GIT_REPOSITORY ${MULTIFLOATS_GIT_REPO}
                GIT_TAG        ${MULTIFLOATS_GIT_TAG}
            )
            FetchContent_Populate(multifloats_fetch)
            add_subdirectory(
                ${multifloats_fetch_SOURCE_DIR}
                ${CMAKE_CURRENT_BINARY_DIR}/_mf EXCLUDE_FROM_ALL)
        endif()
        set(_mf_source_dir "${multifloats_fetch_SOURCE_DIR}")
    endif()

    # EXCLUDE_FROM_ALL does two things here, and both are wanted. It keeps
    # multifloats' tests, benches and Fortran bindings (multifloatsf) out of
    # `make all` — the `multifloats` archive itself still builds, as a link
    # dependency of the mw kernels. And it drops the subdirectory's
    # cmake_install.cmake from our install script, so `cmake --install` does
    # not install multifloats. That second effect used to be undone on purpose
    # (an install(SCRIPT) re-chained _mf/src/cmake_install.cmake to bundle the
    # archive, headers and CMake package); the release tarballs then had to
    # strip the bundle back out with a hand-kept exclude list that mirrored
    # multifloats' install layout. Do not re-add it: see the block comment
    # above EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS for who supplies
    # multifloats instead.

    # What the installed Configs will demand as a minimum. The package version
    # is read back from the ConfigVersion file multifloats just generated — by
    # construction the number find_package() will see from an install of this
    # exact source — and the release version from its VERSION file, the single
    # source of truth multifloats itself configures from.
    set(_mf_package_version "")
    set(_mf_version_file
        "${CMAKE_CURRENT_BINARY_DIR}/_mf/src/multifloatsConfigVersion.cmake")
    if(EXISTS "${_mf_version_file}")
        file(STRINGS "${_mf_version_file}" _mf_package_version
            LIMIT_COUNT 1 REGEX "^set\\(PACKAGE_VERSION \"[0-9]")
        string(REGEX REPLACE "^[^\"]*\"([0-9.]+).*$" "\\1"
            _mf_package_version "${_mf_package_version}")
    endif()
    set(_mf_release_version "")
    if(EXISTS "${_mf_source_dir}/VERSION")
        file(STRINGS "${_mf_source_dir}/VERSION" _mf_release_version
            LIMIT_COUNT 1 REGEX "^[0-9]+\\.[0-9]+\\.[0-9]+")
        string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+"
            _mf_release_version "${_mf_release_version}")
    endif()
    set(EPBLAS_MULTIFLOATS_PACKAGE_VERSION "${_mf_package_version}" PARENT_SCOPE)
    set(EPBLAS_MULTIFLOATS_RELEASE_VERSION "${_mf_release_version}" PARENT_SCOPE)
endfunction()

# ON path.
function(_epblas_use_system_multifloats)
    find_package(multifloats CONFIG REQUIRED)
    message(STATUS "epblas-parallel: using system multifloats "
                   "(${multifloats_DIR})")

    # Same two numbers the subdirectory path records, from the other end: the
    # package version is what find_package() just matched, the release version
    # comes out of the installed version header.
    get_target_property(_mf_include_dirs
        multifloats::multifloats INTERFACE_INCLUDE_DIRECTORIES)
    _epblas_multifloats_release_from_header(_mf_release_version ${_mf_include_dirs})
    set(EPBLAS_MULTIFLOATS_PACKAGE_VERSION "${multifloats_VERSION}" PARENT_SCOPE)
    set(EPBLAS_MULTIFLOATS_RELEASE_VERSION "${_mf_release_version}" PARENT_SCOPE)

    # find_package's IMPORTED target is directory-scoped by default and
    # would be invisible to src/epblas-parallel/multifloats/CMakeLists.txt
    # (consumed from a sibling directory). Promote to GLOBAL so the link
    # `target_link_libraries(mwblas_parallel PUBLIC multifloats)` resolves
    # regardless of which subdir consumes it.
    set_target_properties(multifloats::multifloats PROPERTIES IMPORTED_GLOBAL TRUE)

    # The overlay kernels' link line uses the bare name `multifloats`
    # (matches the add_subdirectory case, where no namespace alias
    # exists in the build tree). Provide the alias here so the same
    # source compiles under either path; install(EXPORT) substitutes
    # the namespaced form in the emitted Targets file automatically.
    if(NOT TARGET multifloats)
        add_library(multifloats ALIAS multifloats::multifloats)
    endif()
endfunction()

# ── OpenMP runtime selection ──────────────────────────────────────────────
# Prefer Intel's libiomp5 as the OpenMP runtime when it's installed. It is
# GOMP-ABI compatible (so GCC-emitted GOMP_* calls resolve against it) but ships
# a lower-overhead thread pool with hot-team reuse (KMP_BLOCKTIME, default 200ms),
# which removes the libgomp futex-wakeup tax that inflates small/medium parallel
# regions — e.g. the kind10 L1 reductions thread cleanly under it with no need
# for OMP_WAIT_POLICY tuning.
#
# Mechanism: pre-seed FindOpenMP's cache vars so every find_package(OpenMP) below
# resolves the runtime library to iomp5. `-fopenmp` stays a COMPILE flag only
# (it's not added at link by the OpenMP:: imported targets), so the link line
# carries iomp5 and NOT libgomp — the two OpenMP runtimes are never mixed.
#
# Detected, never hardcoded as a requirement: falls back silently to the
# compiler default (libgomp for GCC) when iomp5 is absent. Force libgomp with
# -DEPBLAS_PREFER_IOMP5=OFF, or pin a runtime with -DOpenMP_C_LIB_NAMES=gomp.
option(EPBLAS_PREFER_IOMP5 "Use Intel libiomp5 as the OpenMP runtime when found" ON)
if(EPBLAS_PREFER_IOMP5 AND NOT DEFINED OpenMP_C_LIB_NAMES)
    find_library(EPBLAS_IOMP5_LIBRARY NAMES iomp5
        PATHS /opt/intel/oneapi/compiler/latest/lib
              /opt/intel/oneapi/compiler/latest/linux/compiler/lib/intel64_lin
        ENV LD_LIBRARY_PATH)
    if(EPBLAS_IOMP5_LIBRARY)
        message(STATUS "epblas: OpenMP runtime = Intel libiomp5 (${EPBLAS_IOMP5_LIBRARY})")
        set(OpenMP_C_FLAGS "-fopenmp" CACHE STRING "OpenMP C compile flags")
        set(OpenMP_C_LIB_NAMES "iomp5" CACHE STRING "OpenMP C runtime lib names")
        set(OpenMP_CXX_FLAGS "-fopenmp" CACHE STRING "OpenMP CXX compile flags")
        set(OpenMP_CXX_LIB_NAMES "iomp5" CACHE STRING "OpenMP CXX runtime lib names")
        set(OpenMP_iomp5_LIBRARY "${EPBLAS_IOMP5_LIBRARY}" CACHE FILEPATH "iomp5 path")
    else()
        message(STATUS "epblas: libiomp5 not found — OpenMP runtime = compiler default (libgomp)")
    endif()
endif()

if("multifloats" IN_LIST EPBLAS_PARALLEL_BUILT_TARGETS)
    if(EPBLAS_PARALLEL_USE_SYSTEM_MULTIFLOATS)
        _epblas_use_system_multifloats()
    else()
        _epblas_add_multifloats_subdir()
    endif()
    _epblas_report_multifloats_versions()
endif()

add_subdirectory(src/epblas-parallel)
add_subdirectory(src/epblas-openblas)

# ── Composite INTERFACE targets (epblas-parallel package) ─────────
# epblas-parallel::{ey,qx,mw}blas wraps the overlay archive in
# WHOLE_ARCHIVE so every Fortran-callable symbol the overlay defines
# lands in the consumer's binary. Without WHOLE_ARCHIVE a consumer
# that chains another BLAS archive could resolve the same symbol
# from the wrong source; with it, the overlay always wins for the
# routines it covers. No serial baseline behind — a routine the
# overlay does not cover surfaces as an honest link error.
# Placeholder TU: a SHARED library needs at least one source of its own;
# the overlay archive itself is pulled in whole via --whole-archive below.
if(EPBLAS_BUILD_SHARED)
    set(_epblas_shared_dummy ${CMAKE_CURRENT_BINARY_DIR}/epblas_shared_dummy.c)
    file(WRITE ${_epblas_shared_dummy}
        "/* Placeholder TU — the overlay archive is linked in via\n"
        "   --whole-archive; this only satisfies CMake's requirement that a\n"
        "   SHARED library have at least one source file. */\n")
endif()

foreach(_target IN LISTS EPBLAS_PARALLEL_BUILT_TARGETS)
    set(_prefix "${EPBLAS_PARALLEL_PREFIX_${_target}}")
    set(_overlay "${_prefix}blas_parallel")
    set(_composite "${_prefix}blas")

    if(NOT TARGET ${_overlay})
        message(STATUS "composite: ${_overlay} target absent — skipping ${_composite} composite")
        continue()
    endif()

    add_library(${_composite} INTERFACE)
    add_library(epblas-parallel::${_composite} ALIAS ${_composite})

    # OpenMP runtime must land in every executable that links the
    # overlay. The dep on _overlay alone doesn't propagate cleanly
    # through the WHOLE_ARCHIVE generator expression below, so add
    # it directly on the composite's INTERFACE.
    if(OpenMP_C_FOUND)
        target_link_libraries(${_composite} INTERFACE "$<LINK_ONLY:OpenMP::OpenMP_C>")
    endif()

    # Generated version.h lives in the build tree; the INSTALL_INTERFACE half
    # is supplied by INCLUDES DESTINATION on install(TARGETS) further down.
    target_include_directories(${_composite} INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>)

    # Use the namespaced alias inside $<LINK_LIBRARY:...>. install(EXPORT)
    # does NOT introspect generator-expression bodies — it copies them
    # verbatim. The bare target name `${_overlay}` would survive into the
    # installed Targets file and downstream linkers would try `-lqxblas_parallel`
    # against the system search path. The `epblas-parallel::` form resolves to
    # the IMPORTED target the export installs alongside the composite.
    target_link_libraries(${_composite} INTERFACE
        "$<LINK_LIBRARY:WHOLE_ARCHIVE,epblas-parallel::${_overlay}>")

    message(STATUS "composite: epblas-parallel::${_composite} = WHOLE_ARCHIVE(epblas-parallel::${_overlay})")

    # Optional shared sibling: lib${_overlay}.so carrying the same
    # Fortran-callable symbols. --whole-archive forces every object of the
    # static overlay into the .so; the overlay's usage requirements
    # (OpenMP, and multifloats for the mw target) propagate through the
    # generator expression, and OpenMP::OpenMP_C is added directly for the
    # same reason the composite does.
    if(EPBLAS_BUILD_SHARED)
        set(_shared "${_prefix}blas_shared")
        add_library(${_shared} SHARED ${_epblas_shared_dummy})
        add_library(epblas-parallel::${_shared} ALIAS ${_shared})
        set_target_properties(${_shared} PROPERTIES
            OUTPUT_NAME ${_overlay}
            VERSION     ${PROJECT_VERSION}
            SOVERSION   ${PROJECT_VERSION_MAJOR})
        target_link_libraries(${_shared} PRIVATE
            "$<LINK_LIBRARY:WHOLE_ARCHIVE,${_overlay}>")
        if(OpenMP_C_FOUND)
            target_link_libraries(${_shared} PRIVATE OpenMP::OpenMP_C)
        endif()
        message(STATUS "shared: epblas-parallel::${_shared} = lib${_overlay}.so (WHOLE_ARCHIVE ${_overlay})")
    endif()
endforeach()

# ── Install + export ──────────────────────────────────────────────
# Install rules and the two package exports (epblas-parallel,
# epblas-openblas) live in cmake/EpblasInstall.cmake — a third of this
# file, and the one concern here with nothing to say to the others.
# Straight-line include, not a function: it runs in this directory scope
# exactly as it did inline, so the targets and prefix table above are
# what it reads.
include(EpblasInstall)

# Overlay test suite. Needs the fypp executable on PATH (the
# consistency / fuzz / bench drivers are .fypp-templated Fortran).
# Fortran itself is already enabled at the top of this file.
option(BUILD_TESTING "Build the overlay test suite (needs fypp + eplinalg)" ON)
if(BUILD_TESTING)
    enable_testing()

    # Pull the prebuilt eplinalg migrated baseline (eyblas/qxblas/mwblas) for each
    # built precision into the build tree and add it to CMAKE_PREFIX_PATH, so
    # the find_package() probes below resolve without a hand-staged install.
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/FetchEplinalgBaseline.cmake)
    epblas_fetch_eplinalg_baseline()

    # Tests + benches A/B against the migrated baseline, so each
    # built target needs its eplinalg per-target package. Targets
    # without one configure cleanly but contribute no tests.
    # `find_package(<prefix>blas)` transitively imports
    # `eplinalg::blas` (std-precision, carries lsame_/xerbla_) via
    # the per-target Config's find_dependency(eplinalgStdBlas), so
    # no separate probe is needed.
    #
    # One probe per target is enough only as long as that stays true.
    # eplinalg's rule is that a package find_dependency's what it links and
    # nothing else — siblings are the consumer's responsibility (eplinalg
    # CONTEXT §"No sibling-deps inside eplinalg") — so a future baseline that
    # links a precision-specific helper (the v0.18 multifloats baseline still
    # had la_constants_mf / la_xisnan_mf before folding them into the archive)
    # would need that helper find_package'd HERE, ahead of the line below, or
    # its imported target arrives unresolved. As of v0.19.0 no target has one.
    # There is no scaffolding for this on purpose: when it recurs, the
    # baseline's Targets file names an imported target nothing defines and
    # this configure fails loudly on our own machine, first run.
    set(EPBLAS_PARALLEL_TESTABLE_TARGETS "")
    foreach(_target IN LISTS EPBLAS_PARALLEL_BUILT_TARGETS)
        set(_pkg "${EPBLAS_PARALLEL_PREFIX_${_target}}blas")
        find_package(${_pkg} QUIET)
        if(${_pkg}_FOUND)
            message(STATUS "epblas-parallel: tests enabled for target ${_target} (${_pkg} found)")
            list(APPEND EPBLAS_PARALLEL_TESTABLE_TARGETS ${_target})
        else()
            message(STATUS "epblas-parallel: ${_pkg} not on CMAKE_PREFIX_PATH — tests for ${_target} disabled")
        endif()
    endforeach()

    add_subdirectory(test)
endif()
