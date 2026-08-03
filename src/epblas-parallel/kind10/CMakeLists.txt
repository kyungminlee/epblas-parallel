# Hand-written parallel BLAS — kind10 (REAL(KIND=10) / 80-bit long double).
#
# Produces a STATIC archive `${LIB_PREFIX}blas_parallel` (= `eyblas_parallel`
# for kind10) that supplies overlay implementations of the BLAS entry
# points listed below (full L1/L2/L3 coverage for the e/y prefixes).
#
# Linking model: see doc/dev/architecture.md. The top-level CMakeLists.txt
# wraps this archive in an INTERFACE composite (epblas-parallel::eyblas) that
# pulls it in WHOLE_ARCHIVE, so every Fortran-callable symbol the overlay
# defines reaches the consumer. There is no serial baseline behind it — a
# routine the overlay does not cover is an honest link error, not a silent
# fallback. This file builds the archive; the composite lives up top.

set(_kernels
    egemv.c
    ygemv.c
    eger.c
    ygeru.c
    ygerc.c
    esymv.c
    yhemv.c
    etrsv.c
    ytrsv.c
    etrmv.c
    ytrmv.c
    esyr.c
    yher.c
    esyr2.c
    yher2.c
    # L1 BLAS — subroutines + functions
    escal.c
    eaxpy.c
    ecopy.c
    eswap.c
    erot.c
    edot.c
    enrm2.c
    easum.c
    yscal.c
    yescal.c
    yaxpy.c
    ycopy.c
    yswap.c
    yerot.c
    ydotu.c
    ydotc.c
    eynrm2.c
    eyasum.c
    # L2 banded — general
    egbmv.c
    ygbmv.c
    # L2 banded — symmetric / Hermitian
    esbmv.c
    yhbmv.c
    # L2 packed — symmetric / Hermitian mat-vec
    espmv.c
    yhpmv.c
    # L2 banded — triangular mat-vec / solve
    etbmv.c
    ytbmv.c
    etbsv.c
    ytbsv.c
    # L2 packed — triangular mat-vec / solve
    etpmv.c
    ytpmv.c
    etpsv.c
    ytpsv.c
    # L2 packed — sym/Herm rank-1 + rank-2
    espr.c
    yhpr.c
    espr2.c
    yhpr2.c
    # L1 misc — cabs1, iamax, Givens generators
    ecabs1.c
    ieamax.c
    iyamax.c
    erotg.c
    erotm.c
    erotmg.c
    yrotg.c
)

# L3 routines are each split across two translation units: the public
# Fortran entry (parallel driver, *_parallel.c) and an internal
# single-thread worker (*_serial.c). A *_serial worker is (a) reused by the
# L3 routines that call it from inside their own parallel region (egemm/
# ygemm trailing updates), and (b) the fully-serial path its own driver
# delegates to under the omp_in_parallel() nesting guard — opening a nested
# team would trip the libgomp barrier wedge.
# Only the bare routine names (egemm, ygemm, etrsm, …) are Fortran-callable
# overlays — the _serial workers are internal — so these sources are added
# to the build but NOT name-derived into the routine list; the routine names
# are appended by hand below (mirrors the openblas overlay's `_helpers`).
set(_split_sources
    egemm_parallel.c
    egemm_serial.c
    etri_kernel.c
    etrsm_parallel.c
    etrsm_serial.c
    etrsm_kernel.c
    etrsm_pack.c
    etrmm_kernel.c
    etrmm_pack.c
    ygemm_parallel.c
    ygemm_serial.c
    ytrsm_parallel.c
    ytrsm_serial.c
    ytrmm_parallel.c
    ytrmm_serial.c
    ysyrk_parallel.c
    ysyrk_serial.c
    yherk_parallel.c
    yherk_serial.c
    ysyr2k_parallel.c
    ysyr2k_serial.c
    yher2k_parallel.c
    yher2k_serial.c
    ysymm_parallel.c
    ysymm_serial.c
    yhemm_parallel.c
    yhemm_serial.c
    ygemmtr_parallel.c
    ygemmtr_serial.c
    egemmtr_parallel.c
    egemmtr_serial.c
    etrmm_parallel.c
    etrmm_serial.c
    esyrk_parallel.c
    esyrk_serial.c
    esyr2k_parallel.c
    esyr2k_serial.c
    esymm_parallel.c
    esymm_serial.c
)

# Publish the overlay-covered routine names. src/epblas-parallel/CMakeLists.txt
# re-exports them per target as EPBLAS_PARALLEL_OVERLAY_ROUTINES_<target>, and
# test/CMakeLists.txt reads that list to know what to rename when it builds the
# `${prefix}blas_migrated` A/B archive.
# Strip the .c suffix from each kernel filename; the split routines
# (egemm, etrsm, ygemm) are appended by hand (their file basenames don't
# match the routine name — see above).
epblas_kernel_routines(_routines ${_kernels})
list(APPEND _routines egemm etrsm ygemm ytrsm ytrmm ysyrk yherk ysyr2k yher2k ysymm yhemm ygemmtr egemmtr etrmm esyrk esyr2k esymm)
set(EPBLAS_PARALLEL_OVERLAY_ROUTINES "${_routines}" PARENT_SCOPE)

# Archive + alias + c_std_99 + [-O3 <flags>] + guarded -march, via the
# shared helper (cmake/EpblasKindHelpers.cmake). -march comes from
# src/epblas-parallel/CMakeLists.txt (shared knob).
epblas_add_kind_archive(${LIB_PREFIX}blas_parallel
    NAMESPACE epblas-parallel
    LANGUAGE C
    MARCH "${EPBLAS_PARALLEL_MARCH}"
    SOURCES ${_kernels} ${_split_sources}
    COMPILE_OPTIONS
        -ffp-contract=fast
        # Force 16-byte hot-loop alignment. The int->ptrdiff_t index conversion
        # widens integer instruction encodings by one byte each (incl->incq,
        # cmpl->cmpq, movslq, REX prefixes), which shifts GCC's default nop-padding
        # and lands a few hot loops off a 16-byte boundary (ieamax mod16 0->8,
        # eynrm2 loop-body fetch). -falign-loops=16 pins them back, restoring
        # parity; it is neutral on the routines that were already aligned and worse
        # at 32 (over-align).
        -falign-loops=16
        # Use Fortran-style complex arithmetic (skip NaN/Inf checks).
        # Without this, gcc emits __mulxc3/__divxc3 library calls for
        # _Complex long double — measurably slower than the gfortran
        # path used by the migrated archive (e.g. ytrsm OMP=1 was 30%
        # behind migrated until this flag landed).
        -fcx-fortran-rules
)

# enrm2 wants 32-byte loop alignment, not the archive-wide 16. Its Blue's-algo
# hot loop carries a deeper x87 working set than ieamax/eynrm2 (three magnitude
# buckets + four resident thresholds), so where it lands at 16-byte granularity
# swings wildly with final-binary placement: two byte-identical copies of the
# loop measured 1.0x vs 1.46x apart in the SAME binary at -falign-loops=16, and
# the dual-link bench caught par at an unlucky offset (par/ob ~1.20 serial).
# Pinning the loop to a 32-byte boundary makes placement irrelevant: the twin
# copies collapse to 1.000x and par returns to ~0.95 vs ob. Source COMPILE_OPTIONS
# append after the target's -falign-loops=16, and GCC honours the last one.
set_source_files_properties(enrm2.c PROPERTIES COMPILE_OPTIONS "-falign-loops=32")

# Same placement swing on egemm_serial.c: its egemm_beta_prepass scale loop
# (5 instructions, ~20 bytes) is the α-prescale every etrsm/etrmm call runs
# over all of B. At 16-byte granularity it can land at mod-32 = 16 and
# straddle a 32-byte fetch chunk — measured 1.17x slower than ob's
# byte-identical loop sitting 32-aligned and chunk-contained in the same
# binary (the whole ~2% etrmm omp4 small-N deficit). 32-byte pinning makes
# the straddle impossible; the file's long-trip GEMM kernel loops are
# FP/store-bound and indifferent to the wider padding.
set_source_files_properties(egemm_serial.c PROPERTIES COMPILE_OPTIONS "-falign-loops=32")

# Placement-audit pin (objdump straddle scan over all dual harness binaries,
# looking for sub-32-byte backward-jcc loop bodies that cross a 32-byte fetch
# chunk at the archive-wide -falign-loops=16): esyr2k_serial.c had two
# 24-byte inner loops at mod-32 = 24 / 18, both straddling; the packed
# kernels were placement-identical to ob's twins, so only the serial small-N
# path was exposed (the LT/64 serial cell sat at par/mig 1.021). With the pin
# the row clears (worst 1.012/1.003 at REPS=80). ytrsv also showed a 31-byte
# straddling solve loop, but its entry label is jump-only and gcc declines to
# pad it under -falign-loops/-falign-jumps/-falign-functions=32 — not
# flag-fixable, and its residual ~1.02 cluster wanders cell-to-cell (scatter).
set_source_files_properties(esyr2k_serial.c PROPERTIES COMPILE_OPTIONS "-falign-loops=32")

# egbmv: the contiguous-Trans band dot is an 18-byte loop; at the archive-wide
# 16-byte granularity it can land at mod-32 = 16 and straddle a fetch chunk.
# par ties mig (par/mig ~1.003) but the ob leg's byte-identical loop sits
# 32-aligned and reads ~2% faster at N=128-256 (the T/128,256 serial cells).
# Pin to 32 so placement is a non-factor; the strided-Trans and NoTrans loops
# are latency-bound and indifferent to the wider padding.
set_source_files_properties(egbmv.c PROPERTIES COMPILE_OPTIONS "-falign-loops=32")

# OpenMP runtime for the per-kernel #pragma omp regions (the runtime
# choice — Intel libiomp5 preferred via EPBLAS_PREFER_IOMP5 — is handled
# centrally in the top-level CMakeLists).
if(OpenMP_C_FOUND)
    target_link_libraries(${LIB_PREFIX}blas_parallel PUBLIC OpenMP::OpenMP_C)
endif()

# libm: the kernels call sqrt/sqrtl (enrm2/eynrm2 finalize, yrotg, and the
# hemv/spmv/hpmv diagonal paths). PUBLIC so `m` lands in the exported
# INTERFACE_LINK_LIBRARIES — a downstream C consumer linking only this
# package has no other reason to pull libm in, and gcc does not add it
# implicitly. In-tree tests never caught this because they link through
# the gfortran driver, which does.
target_link_libraries(${LIB_PREFIX}blas_parallel PUBLIC m)

# Symbols this archive REFERS to (and the future composite resolves):
# the migrated archive renamed via objcopy in step 0b. We don't link
# anything here — the static archive can carry unresolved externals;
# they're satisfied at executable link time by the composite.
