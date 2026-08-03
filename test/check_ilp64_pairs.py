#!/usr/bin/env python3
"""check_ilp64_pairs.py — every Fortran entry point ships as an LP64/ILP64 pair.

The overlay's public surface is the Fortran by-reference ABI, and every routine
on it exists twice: `name_` taking `int` and `name_64_` taking `int64_t`. Both
are emitted from one `*_ONE(..., INT, SUF)` helper by EPBLAS_FACADE_PAIR
(common/epblas_facade.h), so within a shape the two are identical by
construction. What construction does NOT guarantee is that the shape was routed
through the PAIR macro at all: a routine whose facade is hand-written, or one
added with a copy-pasted `name_` definition, produces an LP64 symbol with no
ILP64 twin and nothing complains until an ILP64 consumer fails to link — long
after the fact, in someone else's build.

That is the gap this closes. Nothing here re-tests the numerics; the fuzz suite
already covers those through `name_`, and the twin runs the same core. It tests
the one property the macro cannot enforce about itself: that the pairing is
total, in both directions.

It also pins the naming convention the pairing rests on. A trailing underscore
means "Fortran entry point" and nothing else — an internal C helper that wears
one is indistinguishable from the real thing, and if its arguments are
ptrdiff_t-by-reference (as the overlay's internals are), a Fortran caller that
reaches it passes INTEGER(4) into an 8-byte read and computes garbage silently.
Four such helpers existed (`{e,y,q,x}trsv_{serial,blocked}_`); they are now
`<routine>_<role>` with no underscore, matching `<routine>_core`.

Usage: check_ilp64_pairs.py <archive.a> [<archive.a> ...]
Exit 0 = every entry point paired, 1 = a violation. Skips (with a note) if nm
is unavailable, since this is a convenience guard and not a build requirement.
"""
import pathlib
import re
import shutil
import subprocess
import sys

# Defined, externally-visible text/weak symbols: `nm` prints "<addr> T <name>".
NM_DEFINED = re.compile(r"^\s*\S*\s+([TW])\s+(\S+)\s*$")

# C++ mangled names (multifloats is a C++ archive) routinely end in `_` as part
# of the mangling — `...PS0_` is a substitution reference, not a Fortran suffix.
# The overlay's actual entry points are extern "C", so they arrive unmangled.
MANGLED = re.compile(r"^_Z")


def entry_points(archive: pathlib.Path) -> set[str]:
    """Base names of the Fortran-ABI symbols defined in `archive`, i.e. the
    symbol with its `_` or `_64_` suffix removed."""
    out = subprocess.run(["nm", "--defined-only", "-g", str(archive)],
                         capture_output=True, text=True, check=True).stdout
    lp64, ilp64 = set(), set()
    for line in out.splitlines():
        m = NM_DEFINED.match(line)
        if not m:
            continue
        name = m.group(2)
        if MANGLED.match(name):
            continue
        if name.endswith("_64_"):
            ilp64.add(name[:-4])
        elif name.endswith("_"):
            lp64.add(name[:-1])
    return lp64, ilp64


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: check_ilp64_pairs.py <archive.a> [...]")
        return 2
    if shutil.which("nm") is None:
        print("SKIP: nm not found — cannot inspect archives.")
        return 0

    fail = False
    total = 0
    for arg in argv:
        archive = pathlib.Path(arg)
        if not archive.is_file():
            print(f"VIOLATION: archive not found: {archive}")
            fail = True
            continue
        lp64, ilp64 = entry_points(archive)
        total += len(lp64 & ilp64)
        for base in sorted(lp64 - ilp64):
            fail = True
            print(f"VIOLATION: {archive.name}: {base}_ has no {base}_64_")
        for base in sorted(ilp64 - lp64):
            fail = True
            print(f"VIOLATION: {archive.name}: {base}_64_ has no {base}_")

    if fail:
        print()
        print("FAIL: a trailing underscore marks a Fortran-ABI entry point, and")
        print("      every entry point is an LP64/ILP64 pair. Route the routine")
        print("      through an EPBLAS_FACADE_* macro (common/epblas_facade.h),")
        print("      which emits both from one definition. If the symbol is an")
        print("      internal helper rather than an entry point, drop the")
        print("      trailing underscore — name it <routine>_<role>, as")
        print("      <routine>_core is named.")
        return 1
    print(f"OK: {total} Fortran entry points, each with both an LP64 (name_)")
    print(f"    and an ILP64 (name_64_) facade.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
