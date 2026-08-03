#!/usr/bin/env python3
"""check_config_template_drift.py — the two Config.cmake.in templates agree.

`cmake/epblas-parallelConfig.cmake.in` and `cmake/epblas-openblasConfig.cmake.in`
solve exactly the same packaging problem: probe OpenMP with whatever language the
consumer actually enabled and forward it onto `OpenMP::OpenMP_C`; include the
plain Targets file; then resolve the C++ side *softly* in its own block so an
unresolvable multifloats costs the consumer the `mw` targets rather than the
whole package. Every branch, every `unset`, every export-set split is the same —
today the stripped bodies are byte-identical apart from two diagnostic strings.

They are still two files, and deliberately so. The logic is shared but the
*prose* is not: `epblas-parallelConfig.cmake.in` carries the full derivation of
why the C/C++ split has to exist, and `epblas-openblasConfig.cmake.in` carries a
short version that points at it. That asymmetry is correct — one canonical
explanation, one cross-reference — and collapsing the pair into a
double-configured fragment would cost it, because the shared body would have to
survive two rounds of @-substitution (`@PACKAGE_INIT@` and
`@EPBLAS_*_REQUIRES_CXX@` expand in different passes) and the result reads far
worse than what it replaces. Same call, same reasoning, as the duplicated L3
commons guarded by check_openblas_common_drift.py.

The cost of that choice is drift, and it is a nasty kind: these templates run on
the *consumer's* machine at find_package() time, so a fix applied to one and not
the other fails for somebody else, on a configuration this project does not
build. Nothing here compiles or links. This guard is what makes "keep them
separate" maintainable — it holds the control flow identical while leaving the
comments free to diverge.

What is normalized away: comments, blank lines, the package name in all its
spellings, and the text of `message()` diagnostics (per-package by nature — one
says "the mw reference archive", the other "the mw (multifloats) targets"). The
message *mode* is NOT normalized: a WARNING silently becoming a STATUS is drift.

Usage: check_config_template_drift.py [cmake_dir]
Exit 0 = the pair agrees, 1 = drift.
"""
import re
import sys
from pathlib import Path

PAIR = ('epblas-parallelConfig.cmake.in', 'epblas-openblasConfig.cmake.in')

# Every spelling of the package name, longest first so the underscore-prefixed
# variable form is consumed before the bare name inside it.
NAMES = [
    ('_epblas_parallel', '_epblas_openblas', '@VAR@'),
    ('EPBLAS_PARALLEL', 'EPBLAS_OPENBLAS', '@PKGU@'),
    ('epblas-parallel', 'epblas-openblas', '@PKG@'),
]

MESSAGE = re.compile(r'\bmessage\s*\(\s*(WARNING|STATUS|FATAL_ERROR|SEND_ERROR)?')
STRING = re.compile(r'"[^"]*"')


def blank_message_text(text):
    """Replace the quoted text of every message() call with one @TEXT@ token.

    Diagnostics name the package's own vocabulary and are meant to differ. The
    mode keyword stays, so a severity change is still reported as drift.
    """
    out, pos = [], 0
    for m in MESSAGE.finditer(text):
        # Walk to the matching close paren, tracking nesting.
        i, depth = text.index('(', m.start()), 0
        while i < len(text):
            if text[i] == '(':
                depth += 1
            elif text[i] == ')':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body_start = m.end()
        out.append(text[pos:body_start])
        out.append(STRING.sub('@TEXT@', text[body_start:i]))
        pos = i
    out.append(text[pos:])
    # Collapse runs of the token: the two files split the same diagnostic across
    # a different number of source lines, which is not drift.
    return re.sub(r'(@TEXT@\s*)+', '@TEXT@\n', ''.join(out))


def normalize(text, side):
    text = re.sub(r'^\s*#.*$', '', text, flags=re.M)      # whole-line comments
    text = re.sub(r'\s+#.*$', '', text, flags=re.M)       # trailing comments
    for par, ob, token in NAMES:
        text = text.replace((par, ob)[side], token)
    text = blank_message_text(text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    return [ln for ln in lines if ln.strip()]


def main(argv):
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent / 'cmake'
    paths = [root / n for n in PAIR]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        print('ERROR: missing template(s): ' + ', '.join(str(p) for p in missing))
        return 1

    norm = [normalize(p.read_text(), i) for i, p in enumerate(paths)]
    if norm[0] == norm[1]:
        print(f'OK: {PAIR[0]} and {PAIR[1]} agree on {len(norm[0])} lines of '
              f'logic after normalizing comments, names and diagnostic text.')
        return 0

    import difflib
    print(f'DRIFT: {PAIR[0]} and {PAIR[1]} no longer implement the same logic.')
    print('A fix applied to one of these runs on the consumer\'s machine and')
    print('not the other. Apply it to both, or justify the split here.\n')
    for line in difflib.unified_diff(norm[1], norm[0], PAIR[1], PAIR[0],
                                     lineterm='', n=2):
        print(line)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
