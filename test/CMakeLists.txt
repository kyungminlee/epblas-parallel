# Overlay test suites — per-target consistency / fuzz / bench /
# perf drivers for the hand-written kernels.

find_program(FYPP fypp REQUIRED)

# ── The long-test gate ───────────────────────────────────────────
# `perf` cases run 100-750 s each and the `sweep` cases run for hours.
# Registering them by default made a bare `ctest --test-dir build` a
# 1087-test, multi-hour run, with nothing but a comment to warn anyone
# who typed the obvious command. Default OFF, so `ctest` means the
# correctness gate (fuzz, shortteam and lint).
#
# This gates `add_test` only. The perf executables are still built
# unconditionally, so the drivers keep their compile and link coverage
# and `ctest`'s contents are the only thing that changes.
#
# The `perf`, `sweep` and `e2e` presets turn it on via the `linux-long`
# configure preset, which shares `build/` with `linux`.
option(EPBLAS_PARALLEL_REGISTER_LONG_TESTS
    "Register the perf and sweep tests with ctest (they run for hours)" OFF)

# Helper for per-target wrapper shims:
#   add_fypp_source(<out_var> <shim.fypp> <body_dir>)
# generates <build>/<target_subdir>/<basename>.f90 from <shim.fypp>,
# with -I pointing at <body_dir> so #:include resolves the shared body
# file. The shim's parent directory name (e.g. `target_kind10`) is
# carried into the build output so per-target shims of the same name
# (every target has its own `fuzz_util.fypp`) don't collide on a
# shared OUTPUT path.
function(add_fypp_source out_var shim_path body_dir)
    get_filename_component(_stem ${shim_path} NAME_WE)
    get_filename_component(_shim_parent ${shim_path} DIRECTORY)
    get_filename_component(_target_subdir ${_shim_parent} NAME)
    set(_out ${CMAKE_CURRENT_BINARY_DIR}/${_target_subdir}/${_stem}.f90)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${_target_subdir})
    # Depend on every .fypp in body_dir so edits to the shared body
    # (or any future #:include sibling) trigger regeneration.
    file(GLOB _body_fypps CONFIGURE_DEPENDS ${body_dir}/*.fypp)
    add_custom_command(
        OUTPUT ${_out}
        COMMAND ${FYPP} -I ${body_dir} ${shim_path} ${_out}
        DEPENDS ${shim_path} ${_body_fypps}
        COMMENT "fypp ${shim_path} -> ${_out}"
        VERBATIM
    )
    set(${out_var} ${_out} PARENT_SCOPE)
endfunction()

# ── Renamed-migrated archives (test/bench-only) ──────────────────
# For each TESTABLE target we objcopy-rename overlay-covered Fortran
# symbols `<r>_` → `<r>_migrated_` in the imported eplinalg per-target
# archive. A single test binary then links the composite (overlay's
# `<r>_`) and the renamed archive (`<r>_migrated_`) and diffs them.
# Two IMPORTED archives per target:
#   ${prefix}blas_migrated         — renames EPBLAS_PARALLEL_OVERLAY_ROUTINES_${target}
#                                    (consumed by test/epblas-parallel/)
#   ${prefix}blas_openblas_migrated — renames EPBLAS_OPENBLAS_OVERLAY_ROUTINES_${target}
#                                    (consumed by test/epblas-openblas/, when the
#                                     epblas-openblas overlay exists for that target)
function(_epblas_make_migrated_archive arch_name routines)
    if(NOT routines)
        return()
    endif()
    set(_redef_file ${CMAKE_CURRENT_BINARY_DIR}/${arch_name}.redef)
    set(_redef_content "")
    foreach(_r ${routines})
        string(APPEND _redef_content "${_r}_ ${_r}_migrated_\n")
    endforeach()
    file(GENERATE OUTPUT ${_redef_file} CONTENT "${_redef_content}")

    set(_archive ${CMAKE_CURRENT_BINARY_DIR}/lib${arch_name}.a)
    add_custom_command(
        OUTPUT ${_archive}
        COMMAND ${CMAKE_OBJCOPY} --redefine-syms=${_redef_file}
                $<TARGET_FILE:eplinalg::${LIB_PREFIX}blas>
                ${_archive}
        # The input archive MUST be in DEPENDS too: the baseline extracts to
        # a version-less path (_deps/eplinalg-<target>/), so an
        # EPLINALG_BASELINE_VERSION bump swaps the archive file in place and
        # only this dependency retriggers the rename — without it the
        # _migrated archive silently stays at the old baseline (the
        # build-system twin of the stale-archive trap).
        DEPENDS ${_redef_file} $<TARGET_FILE:eplinalg::${LIB_PREFIX}blas>
        COMMENT "objcopy: emitting lib${arch_name}.a"
        VERBATIM)
    add_custom_target(${arch_name}_build DEPENDS ${_archive})
    add_library(${arch_name} STATIC IMPORTED GLOBAL)
    set_target_properties(${arch_name} PROPERTIES IMPORTED_LOCATION ${_archive})
    add_dependencies(${arch_name} ${arch_name}_build)
endfunction()

foreach(_target IN LISTS EPBLAS_PARALLEL_TESTABLE_TARGETS)
    set(LIB_PREFIX "${EPBLAS_PARALLEL_PREFIX_${_target}}")
    _epblas_make_migrated_archive(${LIB_PREFIX}blas_migrated
        "${EPBLAS_PARALLEL_OVERLAY_ROUTINES_${_target}}")
    if(TARGET ${LIB_PREFIX}blas_openblas)
        _epblas_make_migrated_archive(${LIB_PREFIX}blas_openblas_migrated
            "${EPBLAS_OPENBLAS_OVERLAY_ROUTINES_${_target}}")
    endif()
endforeach()

add_subdirectory(epblas-parallel)
add_subdirectory(epblas-openblas)

# ── End-to-end perf sweeps (label `sweep`, ~30 min–hours) ─────────
# In-process namespaced dual-link harness: par/ob/mig linked into one
# binary, timed interleaved per rep (benchmark/dual/run_dual.sh). Registered
# only under EPBLAS_PARALLEL_REGISTER_LONG_TESTS, which the `sweep` and
# `e2e` presets set; see the option's comment at the top of this file.
#
# Derived from the targets that actually exist, not from a literal `e q m`.
# The hardcoded list registered dual_sweep_m unconditionally, so
# -DEPBLAS_PARALLEL_BUILD_multifloats=OFF produced a test that configures
# cleanly and then fails at run time on a missing archive.
#
# The family letter is the first character of the target's prefix (ey → e,
# qx → q, mw → m), which is the same mapping run_dual.sh documents at :14.
# All three legs must be present, because step 1 of the script rebuilds
# `${LIB}_parallel`, `${LIB}_openblas` and `${LIB}_migrated_build` before it
# times anything — being TESTABLE covers par and mig but says nothing about
# the epblas-openblas port, which is per-target and incomplete by design.
if(EPBLAS_PARALLEL_REGISTER_LONG_TESTS)
  foreach(_target IN LISTS EPBLAS_PARALLEL_TESTABLE_TARGETS)
    set(_prefix "${EPBLAS_PARALLEL_PREFIX_${_target}}")
    string(SUBSTRING "${_prefix}" 0 1 fam)
    if(NOT TARGET ${_prefix}blas_openblas OR NOT TARGET ${_prefix}blas_migrated)
      continue()
    endif()
    add_test(NAME dual_sweep_${fam}
        COMMAND bash ${PROJECT_SOURCE_DIR}/benchmark/dual/run_dual.sh ${fam})
    set_tests_properties(dual_sweep_${fam} PROPERTIES
        ENVIRONMENT "BUILD=${PROJECT_BINARY_DIR}"
        LABELS "sweep"
        TIMEOUT 14400)
  endforeach()
endif()
