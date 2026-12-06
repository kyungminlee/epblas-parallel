#!/usr/bin/env python3
"""check_raw_alloc.py — scratch memory comes from common/blas_alloc.h only.

An allocation failure in src/epblas-parallel ends the process: the BLAS
interface cannot report one, and blas_scratch_acquire() /
blas_scratch_acquire_zeroed() / blas_pack_arena_reserve() abort with a message
instead of returning NULL. No kernel tests an allocation result, and that is
only sound while every allocation goes through those helpers.

A raw malloc/calloc/aligned_alloc that slips back in compiles, links and passes
every test — the suite never runs out of memory — and brings back exactly what
the policy removed: an unchecked NULL dereference, or a hand-written failure
branch that returns with the output half-updated or skips a worksharing
construct the rest of the team is waiting in. Nothing but a source check sees
it, so this is one.

Scope: every C/C++ source and header under src/epblas-parallel/, except
common/blas_alloc.h itself. Comments and string literals are ignored. The
reference port under src/epblas-openblas/ is out of scope on purpose: it mirrors
upstream's structure and keeps its own inline checks.

C++ containers (std::vector) are not flagged: a failed one throws
std::bad_alloc, nothing here catches it, and the process ends — the same
policy by another route. A `catch` anywhere in the tree would break that
argument, so one is a violation too.

Usage: check_raw_alloc.py [src_dir]
Exit 0 = clean, 1 = violation.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_int_boundary import strip_noise  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = Path("common") / "blas_alloc.h"

RAW = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(malloc|calloc|realloc|reallocarray|aligned_alloc|posix_memalign|memalign"
    r"|valloc|free|strdup|alloca)\s*\(")
# operator new / delete in any spelling (`new T[n]`, `delete[] p`, `new (std::nothrow)`).
NEW_DELETE = re.compile(r"(?<![A-Za-z0-9_])(new|delete)(?![A-Za-z0-9_])")
CATCH = re.compile(r"(?<![A-Za-z0-9_])catch\s*\(")

USE = {
    "malloc": "blas_scratch_acquire(bytes)",
    "aligned_alloc": "blas_scratch_acquire(bytes)",
    "posix_memalign": "blas_scratch_acquire(bytes)",
    "memalign": "blas_scratch_acquire(bytes)",
    "valloc": "blas_scratch_acquire(bytes)",
    "calloc": "blas_scratch_acquire_zeroed(count, size)",
    "free": "blas_scratch_release(p)",
}


def main(argv):
    src = Path(argv[0]) if argv else ROOT / "src" / "epblas-parallel"
    if not src.is_dir():
        print(f"FAIL: no such directory: {src}")
        return 1

    bad = 0
    scanned = 0
    for f in sorted(src.rglob("*")):
        if f.suffix not in (".c", ".cpp", ".h", ".hpp"):
            continue
        if f.relative_to(src) == ALLOWED:
            continue
        scanned += 1
        code = strip_noise(f.read_text())
        for lineno, line in enumerate(code.splitlines(), 1):
            for m in RAW.finditer(line):
                bad += 1
                hint = USE.get(m.group(1))
                print(f"VIOLATION: raw {m.group(1)}() in {f}:{lineno}"
                      + (f" — use {hint}" if hint else ""))
                print(f"    {line.strip()}")
            if f.suffix in (".cpp", ".hpp"):
                for m in NEW_DELETE.finditer(line):
                    bad += 1
                    print(f"VIOLATION: `{m.group(1)}` expression in {f}:{lineno}")
                    print(f"    {line.strip()}")
                if CATCH.search(line):
                    bad += 1
                    print(f"VIOLATION: `catch` in {f}:{lineno} — a handler can "
                          "swallow std::bad_alloc")
                    print(f"    {line.strip()}")

    if scanned == 0:
        print(f"FAIL: no C/C++ sources found under {src}")
        return 1
    if bad:
        print()
        print("FAIL: scratch memory in src/epblas-parallel comes from")
        print("      common/blas_alloc.h, which never returns NULL (it aborts with")
        print("      a message). Use blas_scratch_acquire / _acquire_zeroed /")
        print("      blas_scratch_release, or blas_pack_arena_reserve for retained")
        print("      Level-3 pack buffers, and do not test the result.")
        return 1
    print(f"OK: {scanned} sources under {src.name}/ allocate only through")
    print("    common/blas_alloc.h.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
