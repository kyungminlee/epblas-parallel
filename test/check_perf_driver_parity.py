#!/usr/bin/env python3
"""check_perf_driver_parity.py — the perf drivers cover all three families.

`benchmark/drivers/target_<target>/perf_<routine>.c|.cpp` is the kernel-isolated
timing instrument: one executable per routine, built with -ffunction-sections /
--gc-sections so the overlay and migrated entry points land next to each other.
There is one per routine per target, which means the same driver exists three
times, and the three are not merely similar — after swapping the type preamble
and the family letters, a kind10 driver is *byte-identical* to its kind16 and
multifloats twins. All of them but one (see EXPECTED_HAND_WRITTEN).

That is a duplication kept on purpose. The header on each file says it: these
were generated once and the generator was retired, because a driver is the thing
you edit when you are chasing a specific routine's numbers — pinning a size
list, adding a shape, isolating a transposition — and a generator turns that
one-file edit into a round trip through a template.

The cost of keeping it is the one this guard exists for: a routine can simply be
*missing* on a target and nothing says so. Nothing fails to build (the drivers
are globbed), nothing fails to link, and no test goes red — the instrument is
just blind there. That is not hypothetical: 4e3218c records the dual harness
having exactly this gap, and its commit message records that the gap masked a
real perf regression, because the packed port that fixed qsyrk/qsyr2k NoTrans
was never applied to the complex twins and only surfaced once the gap closed.

So this projects every kind10 driver onto the other two families and requires
the result to be present and to match. Missing is the failure that matters;
drift is the one that is easy to introduce, because "I tuned the size list for
qtrsm" is a sentence with no reason in it to also open perf_etrsm.c.

Extra drivers with no kind10 counterpart are allowed and listed, not failed —
see EXPECTED_EXTRA. They are deliberate one-off experiments on a single family.

Usage: check_perf_driver_parity.py [drivers_dir]
Exit 0 = every kind10 driver has a matching twin on both other families, 1 = not.
"""
import difflib
import re
import sys
from pathlib import Path

# The kind10 preamble, line by line, and what each line becomes on the other
# families. A value of None drops the line. This is the whole of what differs
# between families: the scalar types, their constructors, and the includes they
# need. Everything below the preamble is family-independent by construction.
KIND16_LINES = {
    '#include <complex.h>':
        '#include <quadmath.h>',
    'typedef long double R10;':
        'typedef __float128 Q16;',
    'typedef _Complex long double C10;':
        'typedef _Complex float __attribute__((mode(TC))) X16;',
    '#define R10_FROM(d) ((R10)(d))':
        '#define Q16_FROM(d) ((Q16)(double)(d))',
    '#define C10_FROM(re, im) ((R10)(re) + 1.0iL * (R10)(im))':
        '#define X16_FROM(re, im) ((X16)((Q16)(double)(re) + 1.0i * (Q16)(double)(im)))',
    'static inline R10 Tr_from_d(double d) { return (R10)d; }':
        'static inline Q16 Tr_from_d(double d) { return (Q16)d; }',
    'static inline C10 Tc_from_d(double d) { return (C10)d; }':
        'static inline X16 Tc_from_d(double d) { return (X16)((Q16)d); }',
}

MULTIFLOATS_LINES = {
    # The double-double types are PODs, not arithmetic types, so there is no
    # <complex.h> to include and the FROM macros become functions.
    '#include <complex.h>': None,
    'typedef long double R10;':
        'typedef struct { double v[2]; } MFR;     /* float64x2 layout (POD) */',
    'typedef _Complex long double C10;':
        'typedef struct { MFR r; MFR i; } MFC;    /* complex64x2 layout (POD) */',
    '#define R10_FROM(d) ((R10)(d))':
        'static inline MFR MFR_FROM(double d) { MFR x; x.v[0] = d; x.v[1] = 0.0; return x; }',
    '#define C10_FROM(re, im) ((R10)(re) + 1.0iL * (R10)(im))':
        'static inline MFC MFC_FROM(double re, double im) {\n'
        '    MFC z;\n'
        '    z.r.v[0] = re; z.r.v[1] = 0.0;\n'
        '    z.i.v[0] = im; z.i.v[1] = 0.0;\n'
        '    return z;\n'
        '}',
    'static inline R10 Tr_from_d(double d) { return (R10)d; }':
        'static inline MFR Tr_from_d(double d) { return MFR_FROM(d); }',
    'static inline C10 Tc_from_d(double d) { return (C10)d; }':
        'static inline MFC Tc_from_d(double d) { return MFC_FROM(d, 0.0); }',
}

FAMILY = {
    'kind16': dict(lines=KIND16_LINES, real='Q16', cplx='X16',
                   rp='q', cp='x', ext='.c'),
    'multifloats': dict(lines=MULTIFLOATS_LINES, real='MFR', cplx='MFC',
                        rp='m', cp='w', ext='.cpp'),
}

# Drivers that exist on one family and nowhere else. Allowed, but named here so
# "why does kind16 have two more files than kind10" has an answer in the tree.
EXPECTED_EXTRA = {
    ('kind16', 'perf_xtrsm_blocked.c'):
        '5-way timing+fuzz harness comparing xtrsm_ against the xtrsm_blocked_ '
        'variant at OMP=1/4 — a kind16-specific experiment, not a routine.',
    ('kind16', 'perf_xtrsv_blocked.c'):
        'Same, for xtrsv.',
}

# Twins that exist but deliberately do not match the projection. Every entry
# needs a reason the *type* forced, not a reason someone preferred.
EXPECTED_HAND_WRITTEN = {
    ('multifloats', 'perf_mcabs1.cpp'):
        'MFR is a POD struct, so the `acc += cabs1_(&Z)` sink the other two '
        'families use does not compile; it uses the volatile-xor sink_T idiom '
        'shared with perf_mdot/perf_masum instead.',
}


def project(text, name, fam):
    """Rewrite a kind10 driver as its `fam` twin. Returns (text, twin name)."""
    f = FAMILY[fam]
    out = []
    for line in text.split('\n'):
        if line in f['lines']:
            repl = f['lines'][line]
            if repl is not None:
                out.append(repl)
        else:
            out.append(line)
    text = '\n'.join(out).replace('R10', f['real']).replace('C10', f['cplx'])
    # Rewrite the *run* of leading family letters, not just the first: the
    # mixed-precision routines carry two (eyasum -> qxasum, yerot -> xqrot,
    # yescal -> xqscal), and no routine's second letter is an `e` or a `y` for
    # any other reason. The optional `i` is the integer-return amax prefix.
    twin = re.sub(r'^(i?)([ey]+)',
                  lambda m: m.group(1) + ''.join(
                      f['rp'] if ch == 'e' else f['cp'] for ch in m.group(2)),
                  name)
    # Not \b: the routine name also appears as a suffix (`run_eaxpy`), and `_`
    # is a word character, so a word boundary would miss exactly those.
    return re.sub(r'(?<![A-Za-z0-9])' + re.escape(name), twin, text), twin


def main(argv):
    root = Path(argv[0]) if argv else \
        Path(__file__).resolve().parent.parent / 'benchmark/drivers'
    if not root.is_dir():
        # The default path is the tree this guard exists for, so its absence
        # is a failure; an explicitly named directory may be optional.
        if not argv:
            print(f"FAIL: no such directory: {root}")
            return 1
        print(f"SKIP: no such directory: {root}")
        return 0

    base = root / 'target_kind10'
    if not base.is_dir():
        print(f"FAIL: no kind10 drivers under {root}")
        return 1

    absent = [fam for fam in FAMILY if not (root / f'target_{fam}').is_dir()]
    if absent:
        print(f"FAIL: missing family directory under {root}: "
              + ', '.join(f'target_{fam}' for fam in absent))
        return 1

    missing, drifted, checked, skipped = [], [], 0, 0
    seen = {fam: set() for fam in FAMILY}

    for src in sorted(base.glob('perf_*.c')):
        name = src.stem[len('perf_'):]
        for fam, f in FAMILY.items():
            d = root / f'target_{fam}'
            if not d.is_dir():
                continue
            want, twin_name = project(src.read_text(), name, fam)
            path = d / f'perf_{twin_name}{f["ext"]}'
            seen[fam].add(path.name)
            if not path.exists():
                missing.append((fam, path.name, src.name))
                continue
            if (fam, path.name) in EXPECTED_HAND_WRITTEN:
                skipped += 1
                continue
            got = path.read_text()
            if got != want:
                diff = [l for l in difflib.unified_diff(
                            want.splitlines(), got.splitlines(),
                            f'projected from {src.name}', str(path), lineterm='')
                        if l[:1] in '+-' and l[:3] not in ('---', '+++')]
                drifted.append((fam, path.name, src.name, diff))
                continue
            checked += 1

    extra = []
    for fam, f in FAMILY.items():
        d = root / f'target_{fam}'
        if not d.is_dir():
            continue
        for path in sorted(d.glob(f'perf_*{f["ext"]}')):
            if path.name in seen[fam]:
                continue
            if (fam, path.name) not in EXPECTED_EXTRA:
                extra.append((fam, path.name))

    for fam, name, src in missing:
        print(f"MISSING: {fam}/{name} — no twin for kind10/{src}")
    for fam, name, src, diff in drifted:
        print(f"DRIFT: {fam}/{name} no longer matches kind10/{src} "
              f"({len(diff)} lines):")
        for line in diff[:20]:
            print(f"    {line}")
        if len(diff) > 20:
            print(f"    ... {len(diff) - 20} more")
    for fam, name in extra:
        print(f"UNDECLARED: {fam}/{name} has no kind10 counterpart")

    if missing or drifted or extra:
        print()
        if missing:
            print("FAIL: a routine is timed on kind10 and not on the other")
            print("      families, so the instrument is blind there and a")
            print("      regression on that target has nothing to show it.")
            print("      Port the kind10 driver: the projection this script")
            print("      performs is the whole of the change.")
        if drifted:
            print("FAIL: a driver was edited on one family only. A size list,")
            print("      a shape, or an option letter tuned for one target")
            print("      belongs on all three, or the three stop comparing.")
        if extra:
            print("FAIL: a driver exists that no kind10 driver projects onto.")
            print("      If it is a deliberate single-family experiment, add")
            print("      it to EXPECTED_EXTRA with a one-line reason.")
        return 1

    if checked == 0:
        print(f"FAIL: no perf driver under {root} was compared with a twin.")
        return 1

    print(f"OK: {checked} perf drivers match the kind10 projection across "
          f"{len(FAMILY)} families")
    print(f"    ({skipped} hand-written by necessity, "
          f"{len(EXPECTED_EXTRA)} single-family experiments, both declared).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
