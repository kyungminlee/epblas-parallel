# Parallel BLAS overlay test suite — multi-target driver.
#
# Per target in EPBLAS_PARALLEL_TESTABLE_TARGETS we generate:
#   common/target_<name>/fuzz_util.fypp        → fuzz_util.f90 (per-target shim)
#   consistency/target_<name>/fuzz_*.fypp      → fuzz drivers (overlay vs migrated)
#
# The C/C++ perf harnesses live in benchmark/drivers/target_<name>/perf_*.c|.cpp
# (shared with the epblas-openblas suite); see _perf_target_dir below.
#
# The legacy Fortran bench harness (bench/target_<name>/bench_*.fypp) was
# retired (archived locally under workspace/archive/tests/) — the C perf
# harness is the supported timing path and reports bare wall time (ns/call).
#
# Each test binary links the composite `epblas-parallel::<prefix>blas`
# (WHOLE_ARCHIVE-wrapped overlay) AND the renamed `_migrated` archive
# (`<prefix>blas_migrated` — produced by test/CMakeLists.txt) so a
# single driver can call both `egemm_` and `egemm_migrated_` and
# diff them.
#
# `eplinalg::blas` supplies lsame_/xerbla_: the migrated archive is
# the per-precision eplinalg archive (with overlay routines renamed)
# and references them as U-symbols; the production composite no
# longer drags eplinalg::blas in transitively, so the link line lists
# it explicitly.

# multifloats brings in the Fortran-side module needed by the
# multifloats target's fuzz_util.
set(_have_multifloats_f FALSE)
if(TARGET multifloatsf)
    set(_have_multifloats_f TRUE)
endif()

# Nested-fork guard prerequisites — see the registration in the perf-driver
# loop below. The harness counts forks by wrapping libgomp's entry points at
# link time, so it exists only for GCC's OpenMP runtime and a linker with
# --wrap. Elsewhere the tests are simply not registered.
include(CheckLinkerFlag)
set(_epblas_nested_ok FALSE)
# Imported targets are directory-scoped; the harness itself has an OpenMP
# pragma, so it needs the C target here and not only through ${_composite}.
find_package(OpenMP QUIET COMPONENTS C)
if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND TARGET OpenMP::OpenMP_C)
    check_linker_flag(C "LINKER:--wrap=epblas_nested_probe"
        EPBLAS_PARALLEL_LINKER_HAS_WRAP)
    if(EPBLAS_PARALLEL_LINKER_HAS_WRAP)
        set(_epblas_nested_ok TRUE)
    endif()
endif()
# Every libgomp entry point that starts a team. Each needs a __wrap_ in
# nested_fork_harness.c; a new one libgomp grows shows up as a `threaded`
# routine that forks zero times at top level.
set(_epblas_nested_fork_entries
    GOMP_parallel
    GOMP_parallel_start
    GOMP_parallel_reductions
    GOMP_parallel_sections
    GOMP_parallel_loop_static
    GOMP_parallel_loop_dynamic
    GOMP_parallel_loop_guided
    GOMP_parallel_loop_runtime
    GOMP_parallel_loop_nonmonotonic_dynamic
    GOMP_parallel_loop_nonmonotonic_guided
    GOMP_parallel_loop_nonmonotonic_runtime
    GOMP_parallel_loop_maybe_nonmonotonic_runtime)
# Routines with no threaded path: the harness requires these to fork zero
# times at top level too, so one that gains threading fails until it is
# removed from this pattern.
set(EPBLAS_PARALLEL_NESTED_SERIAL_ONLY "(cabs1|rotg|rotmg|tbsv)$")

foreach(_target IN LISTS EPBLAS_PARALLEL_TESTABLE_TARGETS)
    set(LIB_PREFIX "${EPBLAS_PARALLEL_PREFIX_${_target}}")
    set(_overlay_archive "${LIB_PREFIX}blas_parallel")
    set(_migrated_archive "${LIB_PREFIX}blas_migrated")
    set(_composite "${LIB_PREFIX}blas")

    if(NOT TARGET ${_overlay_archive} OR NOT TARGET ${_migrated_archive})
        message(STATUS "test/blas_parallel: overlay or _migrated absent for "
                       "target '${_target}' — skipping")
        continue()
    endif()

    set(_common_target_dir
        ${CMAKE_CURRENT_SOURCE_DIR}/common/target_${_target})
    if(NOT IS_DIRECTORY ${_common_target_dir})
        message(STATUS "test/blas_parallel: no fuzz_util shim for target "
                       "'${_target}' — skipping")
        continue()
    endif()

    set(_consist_target_dir
        ${CMAKE_CURRENT_SOURCE_DIR}/consistency/target_${_target})
    set(_perf_target_dir
        ${PROJECT_SOURCE_DIR}/benchmark/drivers/target_${_target})

    # Per-target fuzz_util library.
    add_fypp_source(_fuzz_util_src
        ${_common_target_dir}/fuzz_util.fypp
        ${CMAKE_CURRENT_SOURCE_DIR}/common)
    set(_fuzz_common ${LIB_PREFIX}blas_parallel_fuzz_common)
    add_library(${_fuzz_common} STATIC ${_fuzz_util_src})
    # Each fuzz_common library defines a module named `fuzz_util` —
    # they MUST land in separate per-target dirs or the .mod files
    # race to overwrite each other under a shared module directory.
    set(_fuzz_moddir ${CMAKE_CURRENT_BINARY_DIR}/fmod/${_target})
    set_target_properties(${_fuzz_common} PROPERTIES
        Fortran_MODULE_DIRECTORY ${_fuzz_moddir})
    target_include_directories(${_fuzz_common} PUBLIC ${_fuzz_moddir})
    if("${_target}" STREQUAL "multifloats" AND _have_multifloats_f)
        target_link_libraries(${_fuzz_common} PUBLIC
            $<BUILD_INTERFACE:multifloatsf>)
    endif()

    # Consistency tests — overlay vs renamed-migrated diff.
    if(IS_DIRECTORY ${_consist_target_dir})
        file(GLOB _consist_shims CONFIGURE_DEPENDS
            ${_consist_target_dir}/fuzz_*.fypp)
        foreach(_s ${_consist_shims})
            get_filename_component(_name ${_s} NAME_WE)
            add_fypp_source(_src ${_s}
                ${CMAKE_CURRENT_SOURCE_DIR}/consistency)
            add_executable(${_name} ${_src})
            target_link_libraries(${_name} PRIVATE
                ${_fuzz_common}
                ${_composite}
                ${_migrated_archive}
                eplinalg::blas)
            add_test(NAME epblas_parallel_${_name} COMMAND ${_name})
            set_tests_properties(epblas_parallel_${_name} PROPERTIES
                ENVIRONMENT "BLAS_FUZZ_CASES=200"
                LABELS "fuzz")
            # Short-team variant: OMP_THREAD_LIMIT=1 makes every parallel
            # region run on ONE thread while omp_get_max_threads() still
            # reports OMP_NUM_THREADS=6 — the widest possible gap between
            # the requested and the delivered team. A partition sized by
            # max_threads but executed by tid-indexing computes only slice 0
            # here and fails loudly; worksharing (and delivered-team-sized)
            # partitions stay bit-identical. This is the configuration the
            # suite never ran, and the short-team defect shipped through
            # (workspace task 11). Fewer cases: any threaded case trips the
            # structural failure, so 50 is plenty.
            add_test(NAME epblas_parallel_${_name}_shortteam COMMAND ${_name})
            set_tests_properties(epblas_parallel_${_name}_shortteam PROPERTIES
                ENVIRONMENT "BLAS_FUZZ_CASES=50;OMP_NUM_THREADS=6;OMP_THREAD_LIMIT=1"
                LABELS "fuzz;shortteam")
        endforeach()
    endif()

    # (The legacy Fortran bench harness was removed here; archived locally
    # under workspace/archive/tests/epblas-parallel/bench.)

    # C perf harnesses — kernel-isolated timing without the Fortran
    # bench's per-iter realloc/copy asymmetry. The
    # -ffunction-sections + --gc-sections combo keeps overlay and
    # migrated entry points close in the linked binary (avoids
    # ~10% iTLB/page-walk skew from the rest of the eyblas_parallel
    # archive landing between them).
    if(IS_DIRECTORY ${_perf_target_dir})
        file(GLOB _perf_srcs CONFIGURE_DEPENDS
            ${_perf_target_dir}/perf_*.c
            ${_perf_target_dir}/perf_*.cpp)
        foreach(_p ${_perf_srcs})
            get_filename_component(_name ${_p} NAME_WE)
            add_executable(${_name} ${_p})
            target_link_libraries(${_name} PRIVATE
                ${_composite}
                ${_migrated_archive}
                eplinalg::blas)
            # The multifloats migrated reference (mwblas) calls the
            # multifloats Fortran module (dd_mul_dd, …); fp80/quad
            # references are intrinsic and need no runtime. Mirror the
            # fuzz_common link so perf drivers resolve those symbols.
            # Same predicate as the fuzz_common link above (_have_multifloats_f
            # is the one spelling of the "multifloatsf exists" condition).
            if(_have_multifloats_f AND "${_target}" STREQUAL "multifloats")
                target_link_libraries(${_name} PRIVATE
                    $<BUILD_INTERFACE:multifloatsf>)
            endif()
            target_compile_options(${_name} PRIVATE
                -ffunction-sections -fdata-sections)
            target_link_options(${_name} PRIVATE
                LINKER:--gc-sections)
            # Built unconditionally, registered only when asked — see
            # EPBLAS_PARALLEL_REGISTER_LONG_TESTS in test/CMakeLists.txt.
            if(EPBLAS_PARALLEL_REGISTER_LONG_TESTS)
                add_test(NAME epblas_parallel_${_name} COMMAND ${_name})
                set_tests_properties(epblas_parallel_${_name}
                    PROPERTIES LABELS "perf")
            endif()

            # Nested-fork guard (label "nested"): the same driver source,
            # linked behind test/epblas-parallel/nested/nested_fork_harness.c,
            # which runs it once at top level and once from inside a parallel
            # region and counts the teams libgomp is asked to start. See that
            # file for what it proves and why the top-level run is checked too.
            #
            # One size per routine class, chosen so the routine crosses its
            # thread gate (the harness fails a `threaded` routine that never
            # forks, so a size that stops reaching a gate is loud, not
            # silent) while the kind16-complex kernels stay in seconds:
            # Level 3 at 64, Level 1 at 32768, Level 2 at 512.
            if(_epblas_nested_ok)
                string(REGEX REPLACE "^perf_" "" _stem "${_name}")
                if(_stem MATCHES "${EPBLAS_PARALLEL_NESTED_SERIAL_ONLY}")
                    set(_nested_mode serial)
                else()
                    set(_nested_mode threaded)
                endif()
                if(_stem MATCHES "(gemm|gemmtr|symm|hemm|syrk|herk|syr2k|her2k|trmm|trsm)(_blocked)?$")
                    set(_nested_size 64)
                elseif(_stem MATCHES "(asum|axpy|copy|dot|dotc|dotu|nrm2|rot|rotm|scal|swap|amax|cabs1|rotg|rotmg)$")
                    set(_nested_size 32768)
                else()
                    set(_nested_size 512)
                endif()
                set(_nested nested_${_stem})
                add_executable(${_nested} ${_p}
                    ${CMAKE_CURRENT_SOURCE_DIR}/nested/nested_fork_harness.c)
                target_link_libraries(${_nested} PRIVATE
                    ${_composite}
                    ${_migrated_archive}
                    eplinalg::blas
                    OpenMP::OpenMP_C)
                if(_have_multifloats_f AND "${_target}" STREQUAL "multifloats")
                    target_link_libraries(${_nested} PRIVATE
                        $<BUILD_INTERFACE:multifloatsf>)
                endif()
                set(_nested_wraps "LINKER:--wrap=main")
                foreach(_sym ${_epblas_nested_fork_entries})
                    list(APPEND _nested_wraps "LINKER:--wrap=${_sym}")
                endforeach()
                target_link_options(${_nested} PRIVATE ${_nested_wraps})
                add_test(NAME epblas_parallel_${_nested}
                    COMMAND ${_nested} ${_nested_mode})
                set_tests_properties(epblas_parallel_${_nested} PROPERTIES
                    ENVIRONMENT "OMP_NUM_THREADS=4;BLAS_PERF_ITERS=1;BLAS_PERF_WARMUP=1;BLAS_PERF_SIZES=${_nested_size}"
                    PROCESSORS 4
                    TIMEOUT 300
                    LABELS "nested")
            endif()
        endforeach()
    endif()
endforeach()

# Wait-policy livelock regression for etrsm's OMP=4 threading.
#
# etrsm once livelocked ~16-23% of OMP=4 runs: a libgomp lost-wakeup race where
# a barrier wake fired during the *default* finite spin-then-block window gets
# lost, leaving a worker blocked forever. It was fixed structurally by the
# 03f48ac rewrite of etrsm_parallel.c — now a single flat non-nesting parallel
# region with NO explicit barrier (only the implicit join), an omp_in_parallel()
# guard forcing nested calls serial, and no `#pragma omp` in the kernel/pack/
# serial path, so the vulnerable blocked_dispatch dynamic barrier is gone.
#
# Policy note: the race is specific to the spin-then-block window. passive
# (block immediately) and active (spin forever, never block) are both immune;
# only the DEFAULT policy is exposed. So this guard must force that window —
# GOMP_SPINCOUNT=300000 with OMP_WAIT_POLICY unset, so an inherited passive/
# active can't mask it — and run the historical trigger (perf_etrsm, heavy
# 4-thread region churn) under it with a hard TIMEOUT: if a future change
# reintroduces a nested team or a dispatch barrier the run hangs and the TIMEOUT
# fails the suite instead of the wedge resurfacing silently in production.
# The wedge is probabilistic, so one run is a best-effort guard, not a certain
# catch. Verified clean on the current code: 0/30 perf runs + 60k threaded
# regions, no wedge. (memory project-etrsm-omp4-wedge)
if(TARGET perf_etrsm)
    add_test(NAME epblas_parallel_etrsm_wedge_guard COMMAND perf_etrsm)
    set_tests_properties(epblas_parallel_etrsm_wedge_guard PROPERTIES
        ENVIRONMENT_MODIFICATION "OMP_WAIT_POLICY=unset:;GOMP_SPINCOUNT=set:300000;OMP_NUM_THREADS=set:4;BLAS_PERF_ITERS=set:20;BLAS_PERF_TIME_BUDGET=set:0.1"
        TIMEOUT 90
        LABELS "fuzz")
endif()

# Source-level lint: enforce the "int is a boundary-only type" rule. The overlay
# uses ptrdiff_t (sizes/indices/counts), bool (logical flags), and char (BLAS
# option letters) internally; the fixed-width Fortran ABI types int/int64_t are
# confined to the two boundaries in common/ (epblas_facade.h facades + blas_omp.h
# OpenMP wrapper). The guard greps kind10/ kind16/ multifloats/ for any bare
# `int` (comments and string literals stripped) and fails the suite if one
# reappears. No built target needed — it is a pure source check.
find_program(EPBLAS_PARALLEL_PYTHON3 NAMES python3 python)
if(EPBLAS_PARALLEL_PYTHON3)
    add_test(NAME epblas_parallel_int_boundary_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_int_boundary.py)
    set_tests_properties(epblas_parallel_int_boundary_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Source lint: the e/q L3 commons in src/epblas-openblas/common/ are
    # maintained as identical copies (a deliberate call — the tree is a
    # faithful OpenBLAS port and stays readable as one). Nothing about the
    # build notices when an edit lands in only one of the pair, so this guard
    # is what keeps that decision from becoming a slow leak.
    add_test(NAME epblas_openblas_common_drift_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_openblas_common_drift.py)
    set_tests_properties(epblas_openblas_common_drift_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Packaging lint: the two Config.cmake.in templates implement the same
    # OpenMP-probe and soft-C++-resolution logic and must keep implementing it.
    # These run on the CONSUMER's machine at find_package() time, so drift
    # between them breaks somebody else's configure, on a setup this project
    # never builds — nothing here compiles, links or is exercised by the fuzz
    # suite. Comments and diagnostic wording are free to differ; control flow
    # is not.
    add_test(NAME epblas_parallel_config_template_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_config_template_drift.py)
    set_tests_properties(epblas_parallel_config_template_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Coverage lint: the kernel-isolated perf drivers exist once per routine
    # per target, and the three copies are byte-identical after the type
    # preamble and family letters are swapped. The failure this catches is a
    # driver that is simply *absent* on a target: the drivers are globbed, so
    # nothing fails to build, nothing fails to link, and the instrument is
    # blind there with no test going red. 4e3218c is the precedent — the same
    # gap in the dual harness masked a real perf regression until it closed.
    add_test(NAME epblas_parallel_perf_driver_parity_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_perf_driver_parity.py)
    set_tests_properties(epblas_parallel_perf_driver_parity_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Doc lint: the kernels cite shared tuning findings by label ("Addendum 18 /
    # Rule 21"). Those labels were unresolvable for a long time — the numbered
    # source they pointed at never made it into the repo — so ~50 of the best
    # `why` comments in the tree ended in a dead pointer. doc/dev/tuning.md now
    # defines them; this checks that every citation still resolves, that no
    # entry has been orphaned, and that the spelling stays greppable.
    add_test(NAME epblas_parallel_doc_citation_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_doc_citations.py)
    set_tests_properties(epblas_parallel_doc_citation_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Source lint: scratch memory comes from common/blas_alloc.h only. Those
    # helpers abort instead of returning NULL, and no kernel tests an
    # allocation result — sound only while nothing allocates around them. A
    # raw malloc that slips back in passes every test (the suite never runs
    # out of memory), so only a source check can see it.
    add_test(NAME epblas_parallel_raw_alloc_guard
        COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                ${CMAKE_SOURCE_DIR}/test/check_raw_alloc.py)
    set_tests_properties(epblas_parallel_raw_alloc_guard PROPERTIES
        TIMEOUT 60
        LABELS "lint")

    # Symbol-level lint: every Fortran entry point ships as an LP64/ILP64 pair.
    # EPBLAS_FACADE_PAIR emits `name_` and `name_64_` from one definition, so
    # the two are identical by construction — but nothing forces a new routine
    # to go through the macro in the first place, and a hand-written or
    # copy-pasted `name_` leaves the ILP64 half missing until an ILP64 consumer
    # fails to link. This reads the built archives with nm and fails on any
    # unpaired trailing-underscore symbol, in either direction. Unlike the
    # boundary guard it needs the archives, hence the $<TARGET_FILE:> args.
    set(_ilp64_archives "")
    foreach(_target IN LISTS EPBLAS_PARALLEL_TESTABLE_TARGETS)
        set(_arch "${EPBLAS_PARALLEL_PREFIX_${_target}}blas_parallel")
        if(TARGET ${_arch})
            list(APPEND _ilp64_archives "$<TARGET_FILE:${_arch}>")
        endif()
    endforeach()
    if(_ilp64_archives)
        add_test(NAME epblas_parallel_ilp64_pair_guard
            COMMAND ${EPBLAS_PARALLEL_PYTHON3}
                    ${CMAKE_SOURCE_DIR}/test/check_ilp64_pairs.py
                    ${_ilp64_archives})
        set_tests_properties(epblas_parallel_ilp64_pair_guard PROPERTIES
            TIMEOUT 60
            LABELS "lint")
    endif()
endif()

# The scratch allocator's contract (common/blas_alloc.h): aligned, zeroed where
# asked, and — the part every kernel depends on — the process ends with a
# message when the heap says no. The failure cases ask for a size no machine
# can supply and watch a forked child die, so the test needs fork/waitpid.
include(CheckSymbolExists)
check_symbol_exists(fork "unistd.h" EPBLAS_PARALLEL_HAVE_FORK)
if(EPBLAS_PARALLEL_HAVE_FORK)
    add_executable(test_blas_alloc unit/test_blas_alloc.c)
    target_include_directories(test_blas_alloc PRIVATE
        ${CMAKE_SOURCE_DIR}/src/epblas-parallel/common)
    add_test(NAME epblas_parallel_blas_alloc_contract COMMAND test_blas_alloc)
    set_tests_properties(epblas_parallel_blas_alloc_contract PROPERTIES
        TIMEOUT 60
        LABELS "fuzz")
endif()
