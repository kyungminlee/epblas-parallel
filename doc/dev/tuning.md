# Tuning findings: the Addendum and Rule vocabulary

The kernel sources carry ~50 comments of the form *"…backward inner to match
the Fortran reference (Addendum 18 / Rule 21)"*. Those labels are a
cross-reference vocabulary: a handful of tuning decisions recur across dozens
of routines, and rather than restate the whole measurement at every site, a
site states the local reason and cites the shared label.

**The source they were numbered against never made it into this repository.**
The numbering is sparse — Addenda 1, 7, 16–19, 29, 34, 36 and Rules 7, 21, 22,
49 are cited, nothing else — so the original clearly held far more entries than
the tree references. This file does not recover it. What it does is *define the
labels the tree actually cites*, reconstructed from the citing sites themselves,
which state their reasoning inline and are the real evidence either way.

The two series divide as the paired citations (`Addendum 18 / Rule 21`,
`Addendum 19 / Rule 22`) imply:

* an **Addendum** is a measurement — a thing that was tried, on what, with the
  numbers it produced;
* a **Rule** is the directive distilled from it — what to do in new code.

A citation of both means "here is the finding, and here is the standing rule it
became". Where only one exists below, only one was ever cited.

Every label cited in `src/` must appear here: `test/check_doc_citations.py`
(ctest `epblas_parallel_doc_citation_guard`, label `lint`) fails the suite on a
citation with no entry. Adding a new shared finding means adding an entry here
first.

Two platform facts underlie most of what follows; both appear as pitfalls in
[debugging.md](debugging.md#codebase-specific-pitfalls):

* **x87 is a 8-deep register stack.** `long double` arithmetic runs on it, and
  the depth — not the register count — is what an unroll spends. Overflow costs
  `fxch` and spill/reload, which is why several kernels are deliberately *less*
  unrolled than the double-precision instinct suggests.
* **`__float128` is a libquadmath call.** Quad kernels are compute-bound by a
  wide margin, so buffer allocation, thread forks and extra traffic amortize
  almost immediately — the opposite tradeoff from fp80.

---

## Addenda — measurements

### Addendum 1 · fp80 complex: one accumulator, not two

Cited by: `ydotc`, `ydotu`.

The 2-accumulator unroll (commit `add00f58`) was tried on the kind10 complex
dot products to expose ILP and mask x87 `fmul` latency. It lost. Each
`_Complex long double` multiply needs ~6 fp80 slots, so two accumulators plus
temporaries overflow the 8-deep x87 stack and force `fxch`/spill. With a single
accumulator and a pointer walk, gcc's scheduler produces an inner loop close to
gfortran's reference codegen for `ZDOTC`.

The general form: **on kind10 complex, an unroll that would help a real kernel
can cost more in stack pressure than it recovers in ILP.** Measure before
unrolling complex fp80.

### Addendum 7 · `char*` byte-offset shared-index walk

Cited by: `espr`.

Where an inner loop advances two pointers that start from different bases —
`apk = &ap[kk]` and `xp = &x[0]` in the packed-triangular rank-1 update — gcc
does not fold them into a single induction variable, and emits two increments
(9 insns/iter). Writing the walk as an explicit `char*` byte offset shared
between both accesses forces the fold: one `add` per iteration, 8 insns.

Migrated gfortran picks the shared-index form naturally on `espr`'s L path, but
not on U, which is precisely where the differing bases occur. So the explicit
form is only needed where the bases differ.

### Addendum 16 · `if(use_omp)` on the pragma still outlines

Cited by: `egemv`, `ygemv`, `egbmv`, `ygbmv`, `eger`, `ygeru`, `ygerc`,
`esyr`, `esyr2`, `yher`, `yher2`.

`#pragma omp parallel for if(use_omp)` does **not** compile to a runtime branch
around a serial loop. gcc outlines the body into a `._omp_fn` function
unconditionally and calls `GOMP_parallel` with the condition, so the serial path
still pays the outlining tax: the call, the argument struct, and the
`omp_get_*` queries. Measured at **~1–3 µs per call**, which is a visible
fraction of a small kernel's total cost at OMP=1.

Hence the shape these routines all share: branch on `use_omp` in **C source**,
with the loop body in a macro so the parallel and serial paths stay one piece of
code. It matters most for kernels called from inside another routine's parallel
region — `egemv` inside `etrsv_blocked` has `omp_in_parallel()` force
`use_omp=false`, and would otherwise pay the tax N/NB times per solve.

### Addendum 17 · operand order to save an `fxch`

Cited by: `erotm`.

In an fp80 expression, writing the product with the **just-loaded** operand
first lets gcc's x87 backend multiply against top-of-stack instead of exchanging
first. On `erotm`'s imaginary-part products (the same pattern as `yscal`), each
flag-unswitched path shrinks from 14 insns + 2 `fxch` to 12 insns + 1 `fxch` in
the `flag<0` branch.

Small, but it is free and it is stable across gcc versions in this tree.

### Addendum 18 · backward inner walk keeps the working set hot

Cited by: `etrsv`, `ytrsv`. Distilled as **Rule 21**.

In `etrsv` TRANS='T' with lower-stored A, the outer loop descends. If the inner
walk runs *forward*, each outer iteration ends at `x[N-1]` while the next one's
first read is `x[i]` — the opposite end — so under cache pressure `x` is evicted
and re-streamed every iteration. Running the inner walk backward (`k = N-1 … i+1`)
reads `x[i+1..N-1]` in the same direction the previous iteration wrote
`x[i+1]`, keeping the bottom of `x` hot in L1.

**At N=1024 the forward variant collapses to ~0.43× of migrated; backward closes
the gap.** This is also the direction the Fortran reference walks, which is not a
coincidence — the reference's loop order is load-bearing, not incidental.

### Addendum 19 · K-unroll by 2 with split accumulators

Cited by: `etrsv`, `ytrsv`. Distilled as **Rule 22**.

A single-accumulator reduction serializes on the `fmul → fadd` dependency chain
at x87 latency. Unrolling the K loop by 2 into two accumulators (`t0`, `t1`),
summed at the end, breaks the chain. Applied in `etrsv` TRANS='T', `etrmv`
TRANS='T', and the `ytrsv` U-T path.

Note the tension with [Addendum 1](#addendum-1--fp80-complex-one-accumulator-not-two):
two accumulators help on **real** fp80, where a multiply is one slot, and hurt on
**complex** fp80, where it is ~6. The element type decides, not the loop shape.

### Addendum 29 · the blocked-trsv shape

Cited by: `etrsv`, `ytrsv` (`*_blocked`; `qtrsv_blocked` is the original).

One `#pragma omp parallel` wraps the **entire** diagonal walk — not one region
per block. Within it:

* thread 0 calls `<p>trsv_serial` on each diagonal sub-block;
* all threads partition the trailing `gemv` across its long axis and call it on
  their own slice — the inner `gemv`'s OMP fork is gated off by
  `omp_in_parallel()`, so it runs serially per slice (this is the call site that
  motivates [Addendum 16](#addendum-16--ifuse_omp-on-the-pragma-still-outlines));
* two `#pragma omp barrier`s per step.

The serial body is a separately callable `*_serial` entry point precisely so it
is safe to call from inside a parallel region.

### Addendum 34 · under OMP, halving `y` traffic beats the spill

Cited by: `ygemv`.

At OMP=1 the `ygemv` single-column inner loop is faster: J-unrolling by 2 makes
gcc spill the second column pointer `a1` and re-load it on each `fmul`. The
single-column form is what gfortran emits internally for kind10 complex.

Under OMP the bottleneck moves to memory bandwidth — the `y` read-modify-write
dominates — and halving `y` traffic outweighs the spill: **scaling improves from
2.83× to 3.4×**. So `ygemv` uses the single-column form serially and the
J-unrolled form on the parallel path. The same kernel wants different shapes at
different thread counts.

### Addendum 36 · dissolve an in-place dependency with an output buffer

Cited by: `etrmv`, `ytrmv`, `qtrmv`, `xtrmv` (and `esymv`).

`trmv`'s serial reference is the in-place Netlib column sweep, which is
inherently sequential. The threaded path (`incx==1`, large N) dissolves that by
computing into an external buffer, then copying back. Two cases:

* **TRANS='T'/'C'** — `y[j] = dot(op(column j), x)` is disjoint per thread, so
  one shared buffer, no reduction.
* **TRANS='N'** — column `j` scatters into `x[i]`, and cross-thread `j`-ranges
  write overlapping `i` ranges, so each thread needs a private `y_priv` and a
  reduction.

The buffer is worth its allocation because per-column work is high — decisively
so for quad, where libquadmath makes the kernel compute-bound and the fork plus
buffer amortize almost immediately. **The serial reference stays byte-for-byte
the Netlib sweep**; only the threaded path uses the buffer.

---

## Rules — the standing directives

### Rule 7 · unswitch loop-invariant flags in the source

Cited by: `qrotm`, `mrotm` (both trees).

`rotm`'s `dflag` is loop-invariant, so each branch keeps its **own** for-loop —
unswitched at source level, not left to the compiler. Do **not** collapse them
into a single inner loop with a per-element branch: gcc loses the unswitch and
emits **~3× the store instructions**.

Generally: when a loop-invariant flag selects between kernel bodies, write the
bodies out. Do not rely on the optimizer to hoist the branch.

### Rule 21 · the inner walk matches the Fortran reference's direction

Cited by: `etrmv`, `ytrmv`, `etrsv`, `ytrsv`.

Distilled from [Addendum 18](#addendum-18--backward-inner-walk-keeps-the-working-set-hot).
Where the Netlib body walks its inner loop backward (`DO 90 I = J-1,1,-1`,
`DO 110 I = J-1,1,-1`, `DO 70 I = N,J+1,-1`), the overlay walks backward too.

Apply it even where the local measurement does not demand it — `etrmv`'s
forward 2-chain already beats migrated at measured N thanks to x87 latency
hiding, and it *still* walks backward, because a uniform direction across the
`trmv`/`trsv` family is what makes the cache argument checkable rather than
per-site folklore. The sub-class letters (`Sub-class C`, `Sub-class D`) in those
comments name which reference loop is being matched.

### Rule 22 · split accumulators on real fp80 reductions

Cited by: `etrsv`.

Distilled from [Addendum 19](#addendum-19--k-unroll-by-2-with-split-accumulators).
Unroll real fp80 reduction loops by 2 with independent accumulators to break the
`fmul → fadd` chain. Do not extend this to complex fp80 — see
[Addendum 1](#addendum-1--fp80-complex-one-accumulator-not-two).

### Rule 49 · `schedule(static, 1)` for triangular loops

Cited by: `esyr`, `esyr2`, `yher`, `yher2`.

Per-column work in a triangular update is linear in `(N-j)` for lower or `j` for
upper, so plain `schedule(static)` hands thread 0 the heaviest contiguous block
— a **2–3× imbalance**. Round-robin (`schedule(static, 1)`) interleaves heavy and
light columns evenly.

The exception is light bodies, where chunk-1 scheduling overhead outweighs the
imbalance it fixes: `espr` measured `static,8` **~2–8% faster than `static,1`**
across both `uplo` and all N (2026-06-02). Heavier bodies — complex rank-1, any
rank-2 — hide the overhead and prefer `static,1`. So: `static,1` for triangular
work by default, and measure the chunk size when the per-element body is cheap.
