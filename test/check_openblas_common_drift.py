#!/usr/bin/env python3
"""check_openblas_common_drift.py — the e/q L3 commons stay byte-identical.

`src/epblas-openblas/common/` holds the same four L3 files three times, once per
precision family. The e/q pair is not merely similar: after normalizing the
family prefix, the scalar type and the literal suffix, `eblas_l3_real.c` and
`qblas_l3_real.c` are *identical*, and so are both `.h` pairs. That duplication
is deliberate. This tree is a faithful port of OpenBLAS and being readable as
one is the point — `CHECKLIST.md` tracks each routine against the upstream file
it came from so a reviewer can put the two side by side, which a
token-parameterized include would end.

The cost of keeping it is drift: an edit applied to one copy and not its twin
produces two ports that no longer agree, and nothing links, compiles or tests
differently to say so. This guard is what makes "keep it duplicated" a
maintainable choice rather than a slow leak. It normalizes both copies and
requires the residual to be empty apart from the differences below, which are
per-family by nature.

Known and intentional (see EXPECTED): the fp80/quad math builtin in the complex
body, and one comment naming the Fortran KIND. Everything else must match.

The `mw` (multifloats) tree is deliberately NOT compared. Its L3 header is a
genuine reimplementation — task 04 measured 140 of 131 normalized lines
differing — so it is correctly separate, and holding it to this rule would be
holding it to a claim nobody has made about it.

Usage: check_openblas_common_drift.py [common_dir]
Exit 0 = the pair agrees, 1 = drift.
"""
import re
import sys
from pathlib import Path

STEM = r'(?=gemm|symm|syrk|syr2k|trmm|trsm|hemm|herk|her2k|gemmtr)'

# real prefix / complex prefix / macro namespace / float literal suffix
FAMILY = {
    'e': dict(real='e', cplx='y', macro='EBLAS', lit='L'),
    'q': dict(real='q', cplx='x', macro='QBLAS', lit='Q'),
}

# Differences that are per-family by nature, as (e-side, q-side) substrings.
# A pair listed here is normalized to the same token; anything NOT listed here
# and not covered by the prefix/type/literal rules is reported as drift. Keep
# this list short and keep it justified — every entry is a place where the two
# ports have genuinely diverged and someone decided that was correct.
EXPECTED = [
    # fp80 has a libm name; quad reaches for the builtin.
    ('fabsl(', '__builtin_fabsf128('),
    # Prose naming the Fortran KIND of the element type.
    ('COMPLEX(KIND=10)', 'COMPLEX(KIND=16)'),
    # Prose naming the mantissa width.
    ('80-bit', '128-bit'),
]

PAIRS = ['l3_real.c', 'l3_real.h', 'l3_complex.c', 'l3_complex.h']


def normalize(text, fam):
    """Erase everything that differs *because* of the family, keep the rest."""
    c = FAMILY[fam]
    side = 0 if fam == 'e' else 1
    for i, (e_side, q_side) in enumerate(EXPECTED):
        text = text.replace((e_side, q_side)[side], f'@X{i}@')
    # Scalar types, longest spelling first so the complex form wins. Each
    # side loses only its own spelling, so the other family's type in a file
    # survives normalization and shows up as drift.
    text = text.replace(('_Complex long double', '__complex128')[side], '@CS@')
    text = text.replace(('long double', '__float128')[side], '@S@')
    # quadmath is a quad-only dependency, not a divergence.
    text = re.sub(r'^#include <quadmath\.h>\n', '', text, flags=re.M)
    text = text.replace(('kind10', 'kind16')[side], '@K@')
    text = re.sub(r'\b' + c['macro'] + r'_', '@MACRO@_', text)
    text = re.sub(r'\b' + c['real'] + r'blas_', '@ns@_', text)
    text = re.sub(r'\b' + c['real'] + STEM, '@r@', text)
    text = re.sub(r'\b' + c['cplx'] + STEM, '@c@', text)
    text = re.sub(r'(\d)' + c['lit'] + r'\b', r'\1@lit@', text)
    return text.splitlines()


def main(argv):
    root = Path(argv[0]) if argv else \
        Path(__file__).resolve().parent.parent / 'src/epblas-openblas/common'
    if not root.is_dir():
        # The default path is the copy this guard exists for, so its absence
        # is a failure; an explicitly named directory may be optional.
        if not argv:
            print(f"FAIL: no such directory: {root}")
            return 1
        print(f"SKIP: no such directory: {root}")
        return 0

    import difflib
    drift = 0
    compared = 0
    for stem in PAIRS:
        a, b = root / f'eblas_{stem}', root / f'qblas_{stem}'
        if not (a.exists() and b.exists()):
            drift += 1
            print(f"MISSING: {a.name} / {b.name} not both present")
            continue
        compared += 1
        na = normalize(a.read_text(), 'e')
        nb = normalize(b.read_text(), 'q')
        diff = [l for l in difflib.unified_diff(na, nb, a.name, b.name, lineterm='')
                if l[:1] in '+-' and l[:3] not in ('---', '+++')]
        if diff:
            drift += 1
            print(f"DRIFT: {a.name} and {b.name} no longer agree "
                  f"({len(diff)} lines):")
            for line in diff[:20]:
                print(f"    {line}")
            if len(diff) > 20:
                print(f"    ... {len(diff) - 20} more")

    if drift:
        print()
        print("FAIL: the e/q L3 commons are maintained as identical copies, so a")
        print("      change to one belongs in the other. Apply the same edit to")
        print("      the twin. If the difference is genuinely per-family (a")
        print("      scalar builtin, a width in prose), add it to EXPECTED in")
        print("      this script with a one-line reason.")
        return 1

    print(f"OK: {compared} e/q file pairs in {root.name}/ are identical after")
    print(f"    normalizing family prefix, scalar type and literal suffix.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
