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

Four checks, because each earlier one alone had a blind spot. A call site that
wrote

    ptrdiff_t tid = omp_get_thread_num();

declares no `int` and so reads clean to the bare-`int` scan, while doing exactly
what the rule forbids: widening the runtime's int itself instead of letting the
boundary wrapper do it. The pattern spread to 404 sites unchallenged, and it
carried a real defect with it — dividing a range by blas_omp_max_threads() (the
team you asked for) while indexing by omp_get_thread_num() (the team you got)
leaves the tail uncomputed whenever the two differ. So the second check bans the
raw omp_get_*() queries outside common/blas_omp.h and names the wrapper to use.

The second check enforces the spelling, not the semantics: a site that calls the
*wrapper* blas_omp_thread_num() inside a `#pragma omp parallel num_threads(k)`
region still partitions by the requested team while indexing by the delivered
one — num_threads() is a request, and short teams (OMP_DYNAMIC, OMP_THREAD_LIMIT,
nested regions) silently leave slices uncomputed. That shape shipped in 4 overlay
files and 66 reference-tree files after the second check landed. So the third
check is semantic and region-scoped: any bare `#pragma omp parallel` region whose
body reads the thread id (raw or wrapper spelling) must either use a worksharing
`#pragma omp for` (every iteration executes regardless of team size) or read the
delivered team size (num_threads, raw or wrapper) so the partition can match the
team it actually got. It scans BOTH src/epblas-parallel/ and src/epblas-openblas/
— the reference tree keeps raw omp spellings by design, so checks 1–2 do not
apply there, but the short-team defect class does.

The third check has its own blind spot: one `omp for` anywhere clears the whole
region. kind16 trmv had three arms in one region, two worksharing and one
walking `rng[tid] .. rng[tid + 1]` by hand over a table cut for the requested
team, and read clean. The fourth check flags that walk itself — see
check_manual_walk.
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

# --- check 3: short-team partition semantics (both source trees) ------------

SHORTTEAM_ROOTS = ["epblas-parallel", "epblas-openblas"]

# A bare parallel region: `#pragma omp parallel` NOT immediately followed by a
# worksharing kind (`parallel for` carries its own guarantee — the loop runs
# every iteration no matter how many threads the runtime delivers).
BARE_PARALLEL = re.compile(r"#pragma\s+omp\s+parallel(?!\s+for\b)")
# Thread-id read, raw or wrapper spelling.
THREAD_ID = re.compile(r"(?<![A-Za-z0-9_])(?:omp_get|blas_omp)_thread_num\s*\(")
# Delivered-team read, raw or wrapper spelling. Note this cannot confuse the
# `num_threads(k)` pragma clause: the clause has no omp_get/blas_omp prefix,
# and we only scan the region BODY (after the opening brace) anyway.
DELIVERED = re.compile(r"(?<![A-Za-z0-9_])(?:omp_get|blas_omp)_num_threads\s*\(")
# Worksharing inside the region body.
WORKSHARE_FOR = re.compile(r"#pragma\s+omp\s+(?:parallel\s+)?for\b")


def region_body(code: str, start: int):
    """Return (body, end) for the parallel region whose directive ends at
    `start`: skip the rest of the pragma line(s) (honouring `\\` continuations),
    then either brace-match a compound statement or take a single statement up
    to `;`. Works on noise-stripped text."""
    i = start
    n = len(code)
    # Consume to end of the directive, following backslash continuations.
    while i < n:
        j = code.find("\n", i)
        j = n if j == -1 else j
        if code[i:j].rstrip().endswith("\\"):
            i = j + 1
        else:
            i = j
            break
    # Skip whitespace AND preprocessor lines to the region's first token —
    # the sources bracket the pragma in `#ifdef _OPENMP` / `#endif`, so an
    # `#endif` routinely sits between the directive and the `{`.
    while True:
        while i < n and code[i] in " \t\n\r":
            i += 1
        if i < n and code[i] == "#":
            j = code.find("\n", i)
            j = n if j == -1 else j
            while code[i:j].rstrip().endswith("\\") and j < n:
                i2 = j + 1
                j = code.find("\n", i2)
                j = n if j == -1 else j
            i = j
        else:
            break
    if i >= n:
        return "", n
    if code[i] != "{":
        j = code.find(";", i)
        j = n if j == -1 else j + 1
        return code[i:j], j
    depth = 0
    j = i
    while j < n:
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return code[i + 1:j], j + 1
        j += 1
    return code[i + 1:], n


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


# --- check 4: a hand-indexed partition walk hiding behind a sibling omp for --
#
# Check 3 clears a region as soon as it contains one `omp for`. That is too
# generous when the region has several arms and only some of them workshare:
# kind16 trmv walked `for (j = rng[tid]; j < rng[tid + 1]; ++j)` by hand in one
# arm, with rng[] cut for the requested team, beside two arms that used
# `omp for`. So: inside a bare region, a for-loop bounded by a table indexed
# with the thread id is a violation unless that region reads the delivered
# team size (the only thing such a table can legitimately be cut by).
TID_VAR = re.compile(
    r"([A-Za-z_]\w*)\s*=\s*(?:\([^()]*\)\s*)?(?:omp_get|blas_omp)_thread_num\s*\(")


def manual_partition_walk(body: str):
    """Offset of the first for-loop in `body` whose bounds are table[tid] and
    table[tid + 1] for a thread-id variable (or direct call), else None."""
    tids = set(TID_VAR.findall(body))
    alts = [re.escape(t) for t in sorted(tids)]
    alts.append(r"(?:omp_get|blas_omp)_thread_num\s*\(\s*\)")
    tid = "(?:" + "|".join(alts) + ")"
    walk = re.compile(
        r"\bfor\s*\([^;{}]*=\s*([A-Za-z_]\w*)\s*\[\s*" + tid + r"\s*\]\s*;"
        r"[^;{}]*\b\1\s*\[\s*" + tid + r"\s*\+\s*1\s*\]")
    m = walk.search(body)
    return None if m is None else m.start()


def check_manual_walk(src_root: pathlib.Path, repo_root: pathlib.Path,
                      trees=None) -> bool:
    """Check 4. Returns True if any bare-parallel region walks a tid-indexed
    partition table by hand without reading the delivered team size."""
    bad = False
    for tree in (trees or SHORTTEAM_ROOTS):
        for f in sorted((src_root / tree).rglob("*")):
            if f.suffix not in (".c", ".cpp", ".h", ".hpp"):
                continue
            rel = f.relative_to(repo_root)
            code = strip_noise(f.read_text())
            pos = 0
            while True:
                m = BARE_PARALLEL.search(code, pos)
                if m is None:
                    break
                body_start = m.end()
                body, pos = region_body(code, m.end())
                off = manual_partition_walk(body)
                if off is not None and not DELIVERED.search(body):
                    bad = True
                    at = code.find(body, body_start) + off
                    lineno = code.count("\n", 0, at) + 1
                    print(f"VIOLATION: hand-indexed partition walk in {rel}:{lineno}")
                    print("    for-loop bounded by table[tid]..table[tid + 1] in a")
                    print("    region that never reads the delivered team size")
    return bad


def check_shortteam(src_root: pathlib.Path, repo_root: pathlib.Path) -> bool:
    """Check 3. Returns True if any bare-parallel region indexes by thread id
    without worksharing and without reading the delivered team size."""
    bad = False
    for tree in SHORTTEAM_ROOTS:
        for f in sorted((src_root / tree).rglob("*")):
            if f.suffix not in (".c", ".cpp", ".h", ".hpp"):
                continue
            rel = f.relative_to(repo_root)
            code = strip_noise(f.read_text())
            pos = 0
            while True:
                m = BARE_PARALLEL.search(code, pos)
                if m is None:
                    break
                body, pos = region_body(code, m.end())
                if (THREAD_ID.search(body)
                        and not WORKSHARE_FOR.search(body)
                        and not DELIVERED.search(body)):
                    bad = True
                    lineno = code.count("\n", 0, m.start()) + 1
                    print(f"VIOLATION: short-team partition hazard in {rel}:{lineno}")
                    print("    bare `#pragma omp parallel` region indexes by the thread")
                    print("    id but neither uses a worksharing `omp for` nor reads the")
                    print("    delivered team size")
    return bad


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
    shortteam = check_shortteam(ROOT / "src", ROOT)
    if shortteam:
        print()
        print("FAIL: num_threads(k) is a request, not a promise — OMP_DYNAMIC,")
        print("      OMP_THREAD_LIMIT, and nested regions all deliver smaller teams,")
        print("      and a tid-indexed partition then leaves slices uncomputed.")
        print("      Either workshare over the slice index:")
        print("          #pragma omp parallel for schedule(static, 1) num_threads(k)")
        print("          for (t = 0; t < k; ++t) { ... }")
        print("      (every slice executes for any delivered team size), or size the")
        print("      partition by the DELIVERED team read inside the region:")
        print("          blas_omp_num_threads() / omp_get_num_threads().")
    manual_walk = check_manual_walk(ROOT / "src", ROOT)
    if manual_walk:
        print()
        print("FAIL: a table indexed by the thread id was cut for some team size,")
        print("      and nothing in this region shows it was the delivered one. An")
        print("      `omp for` in a sibling arm does not cover this arm. Workshare")
        print("      over the slice index instead:")
        print("          #pragma omp for schedule(static, 1)")
        print("          for (b = 0; b < nparts; ++b)")
        print("              for (j = rng[b]; j < rng[b + 1]; ++j) { ... }")
    if bare_int or raw_omp or shortteam or manual_walk:
        return 1
    print("OK: no bare 'int' and no raw omp_get_*() in kind10/ kind16/ multifloats/")
    print("    (boundary-only rule holds); no tid-indexed bare parallel region in")
    print("    src/epblas-parallel/ or src/epblas-openblas/, and no hand-indexed")
    print("    partition walk beside an omp for (short-team rules hold).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
