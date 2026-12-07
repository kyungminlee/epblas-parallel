# epblas-openblas — multifloats (double-double, multifloats::float64x2 /
# std::complex<float64x2>).
#
# OpenBLAS D and Z source ports, retyped to the multifloats double-double
# type. Faithful hand-port of the kind10 tree (same algorithm, threading,
# and thresholds — only the element type and its libm/literal surface
# differ); the port conventions are documented in
# src/epblas-openblas/CHECKLIST.md.
#
# C++ (not C) because the double-double type is a C++ struct with operator
# overloads; complex arithmetic runs on the layout-compatible
# std::complex<float64x2> (reinterpret_cast at the complex64x2 ABI
# boundary). Built with -ffp-contract=on (NOT =fast — fast folds across the
# error-free two_prod/two_sum transforms) and WITHOUT -ffast-math.
#
# Builds a STATIC archive `${LIB_PREFIX}blas_openblas` (mwblas_openblas)
# consumed only by test/epblas-openblas/. NOT wired into the public
# `epblas-parallel::${LIB_PREFIX}blas` composite.
#
# Adding a routine:
#   1. Drop the ported source into this directory, e.g. waxpy.cpp
#   2. Append the filename to _kernels below.
#   3. The matching test/epblas-openblas/.../target_multifloats/ shim picks
#      it up automatically.

# The master driver finds only OpenMP::OpenMP_C; the DD kernels are C++.
find_package(OpenMP COMPONENTS CXX)

set(_kernels
    # ── L1 real ──
    maxpy.cpp
    mcopy.cpp
    mswap.cpp
    mscal.cpp
    mdot.cpp
    mnrm2.cpp
    masum.cpp
    imamax.cpp
    mrot.cpp
    mrotg.cpp
    mrotm.cpp
    mrotmg.cpp
    # ── L1 complex ──
    waxpy.cpp
    wcopy.cpp
    wswap.cpp
    wscal.cpp
    wmscal.cpp
    wdotu.cpp
    wdotc.cpp
    mwnrm2.cpp
    mwasum.cpp
    wmrot.cpp
    wrotg.cpp
    iwamax.cpp
    mcabs1.cpp
    # ── L2 real ──
    mgemv.cpp
    mger.cpp
    msymv.cpp
    msyr.cpp
    msyr2.cpp
    mspr.cpp
    mspr2.cpp
    mspmv.cpp
    msbmv.cpp
    mgbmv.cpp
    mtrmv.cpp
    mtrsv.cpp
    mtbmv.cpp
    mtbsv.cpp
    mtpmv.cpp
    mtpsv.cpp
    # ── L2 complex (general / triangular / band / packed) ──
    wgemv.cpp
    wgeru.cpp
    wgerc.cpp
    wgbmv.cpp
    wtrmv.cpp
    wtrsv.cpp
    wtbmv.cpp
    wtbsv.cpp
    wtpmv.cpp
    wtpsv.cpp
    # ── L2 complex Hermitian ──
    whemv.cpp
    whbmv.cpp
    wher.cpp
    wher2.cpp
    whpmv.cpp
    whpr.cpp
    whpr2.cpp
    # ── L3 real ──
    mgemm.cpp
    msymm.cpp
    msyrk.cpp
    msyr2k.cpp
    mtrmm.cpp
    mtrsm.cpp
    mgemmtr.cpp
    # ── L3 complex ──
    wgemm.cpp
    wsymm.cpp
    wsyrk.cpp
    wsyr2k.cpp
    wtrmm.cpp
    wtrsm.cpp
    wgemmtr.cpp
    whemm.cpp
    wherk.cpp
    wher2k.cpp
)

# Internal helper sources — shared L3 kernel + packers (DD ports of the
# kind10 eblas_l3_{real,complex}.c). They contribute symbols to the archive
# but are not Fortran-callable, so they're listed separately from `_kernels`
# and NOT included in `EPBLAS_OPENBLAS_OVERLAY_ROUTINES`.
set(_helpers
    ../common/mblas_l3_real.cpp
    ../common/mblas_l3_complex.cpp
)

# Publish the overlay-covered routine set so the driver in
# src/epblas-openblas/CMakeLists.txt knows which symbols to objcopy-rename
# in the matching `${LIB_PREFIX}blas_openblas_migrated` archive.
epblas_kernel_routines(_routines ${_kernels})
set(EPBLAS_OPENBLAS_OVERLAY_ROUTINES "${_routines}" PARENT_SCOPE)

# Archive + alias + cxx_std_17 + [-O3 <flags>] + guarded -march, via the
# shared helper (cmake/EpblasKindHelpers.cmake). EXPORT_NAME rationale:
# see kind10/CMakeLists.txt.
epblas_add_kind_archive(${LIB_PREFIX}blas_openblas
    NAMESPACE epblas-openblas
    LANGUAGE CXX
    MARCH "${EPBLAS_OPENBLAS_MARCH}"
    EXPORT_NAME ${LIB_PREFIX}blas
    COMMON_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../common
    SOURCES ${_kernels} ${_helpers}
    COMPILE_OPTIONS
        # NOT =fast: fast contracts across statements and breaks the
        # error-free two_prod/two_sum transforms the DD type relies on.
        # multifloats >= 0.12.0 exports -ffp-contract=off PUBLIC, and it
        # lands after this flag on the command line, so off is what the
        # kernels are compiled with. This stays as the floor for a
        # multifloats that does not pin it (older, or configured with
        # MULTIFLOATS_PIN_FP_SEMANTICS=OFF).
        -ffp-contract=on
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(${LIB_PREFIX}blas_openblas PRIVATE OpenMP::OpenMP_CXX)
endif()
# multifloats supplies the float64x2 type + its libm surface (sqrtdd,
# ldexpdd, c*dd, …); m for any residual double-precision libm calls; the C++
# runtime for this archive's own C++ objects, which a C consumer's linker
# driver does not supply — see the EPBLAS_CXX_RUNTIME_LIBRARIES block in the
# top-level CMakeLists.txt.
target_link_libraries(${LIB_PREFIX}blas_openblas
    PUBLIC m ${EPBLAS_CXX_RUNTIME_LIBRARIES})
target_link_libraries(${LIB_PREFIX}blas_openblas PRIVATE multifloats)
