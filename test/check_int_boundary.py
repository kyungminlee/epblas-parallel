#!/usr/bin/env python3
"""check_int_boundary.py — enforce the "int is a boundary-only type" rule.

Inside the parallel BLAS overlay, numbers are ptrdiff_t, logical flags are bool,
and BLAS option letters (uplo/trans/diag/side) are char. The fixed-width Fortran
ABI types (`int` / `int64_t`) are allowed ONLY at the two boundaries, both of
which live in common/:

  * common/epblas_facade.h — the LP64 `name_` / ILP64 `name_64_` facades
                             (the public Fortran by-reference ABI).
  * common/blas_omp.h      — the OpenMP runtime wrappers (omp_get_max_threads(),
                             omp_get_num_threads() and omp_get_thread_num() all
                             return int; widened to ptrdiff_t at the boundary).

Everything under kind10/ kind16/ multifloats/ must be free of bare `int`
declarations. This guard strips comments and string/char literals, then flags any
remaining bare `int` token. Run standalone or via ctest
(epblas_parallel_int_boundary_guard). Exit 0 = clean, 1 = violation.

Two checks, because the first one alone had a blind spot. A call site that wrote

    ptrdiff_t tid = omp_get_thread_num();

declares no `int` and so reads clean to the bare-`int` scan, while doing exactly
what the rule forbids: widening the runtime's int itself instead of letting the
boundary wrapper do it. The pattern spread to 404 sites unchallenged, and it
carried a real defect with it — dividing a range by blas_omp_max_threads() (the
team you asked for) while indexing by omp_get_thread_num() (the team you got)
leaves the tail uncomputed whenever the two differ. So the second check bans the
raw omp_get_*() queries outside common/blas_omp.h and names the wrapper to use.
"""
import re
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "epblas-parallel"
# Precision axis; the canonical table is doc/dev/architecture.md §"Three precision targets".
DIRS = ["kind10", "kind16", "multifloats"]

# bare `int` type token, not glued into a longer identifier (int64_t, uint, …)
BARE_INT = re.compile(r"(?<![A-Za-z0-9_])int(?![A-Za-z0-9_])")

# Raw OpenMP thread queries. Each returns int, so every one of these is an
# int boundary; they belong in common/blas_omp.h and nowhere else.
RAW_OMP = re.compile(r"(?<![A-Za-z0-9_])omp_get_(max_threads|num_threads|thread_num)\s*\(")
OMP_WRAPPER = {
    "max_threads": "blas_omp_max_threads()",
    "num_threads": "blas_omp_num_threads()",
    "thread_num": "blas_omp_thread_num()",
}


def strip_noise(text: str) -> str:
    """Blank out block comments, line comments, and string/char literals so the
    word `int` inside prose or text is not mistaken for a declaration. Replaces
    each with same-length blanks (newlines preserved) to keep line numbers."""
    out = []
    i, n = 0, len(text)
    while i < n:
        two = text[i:i + 2]
        c = text[i]
        if two == "/*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif two == "//":
            j = text.find("\n", i)
            j = n if j == -1 else j
            out.append(" " * (j - i))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\\":
                    j += 1
                j += 1
            j = min(j + 1, n)
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def main() -> int:
    bare_int = False
    raw_omp = False
    for d in DIRS:
        for f in sorted((SRC / d).rglob("*")):
            if f.suffix not in (".c", ".cpp", ".h"):
                continue
            rel = f.relative_to(ROOT)
            code = strip_noise(f.read_text())
            for lineno, line in enumerate(code.splitlines(), 1):
                if BARE_INT.search(line):
                    bare_int = True
                    print(f"VIOLATION: bare 'int' in {rel}:{lineno}")
                    print(f"    {line.strip()}")
                for m in RAW_OMP.finditer(line):
                    raw_omp = True
                    call = f"omp_get_{m.group(1)}()"
                    print(f"VIOLATION: raw {call} in {rel}:{lineno}"
                          f" — use {OMP_WRAPPER[m.group(1)]}")
                    print(f"    {line.strip()}")
    if bare_int:
        print()
        print("FAIL: 'int' is a boundary-only type. Use ptrdiff_t (sizes/indices/")
        print("      counts), bool (logical flags), or char (BLAS option letters).")
        print("      int/int64_t are allowed only in common/epblas_facade.h and")
        print("      common/blas_omp.h.")
    if raw_omp:
        print()
        print("FAIL: the OpenMP runtime queries return int, so they are a boundary")
        print("      and belong in common/blas_omp.h. Call the wrappers instead.")
        print("      They are not interchangeable: blas_omp_max_threads() is the")
        print("      team you could get, blas_omp_num_threads() the one you are in.")
        print("      A partition must divide by the latter and index by")
        print("      blas_omp_thread_num(), or its tail goes uncomputed — prefer")
        print("      blas_part_bound(total, tid, blas_omp_num_threads()), which")
        print("      cannot be spelled wrongly.")
    if bare_int or raw_omp:
        return 1
    print("OK: no bare 'int' and no raw omp_get_*() in kind10/ kind16/ multifloats/")
    print("    (boundary-only rule holds).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
