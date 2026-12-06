#!/usr/bin/env python3
"""check_doc_citations.py — every cited tuning label resolves to a definition.

The kernel sources cite shared tuning findings by label: "…backward inner to
match the Fortran reference (Addendum 18 / Rule 21)". Roughly fifty such
citations bind about a dozen decisions across the tree, and they are the
load-bearing *why* comments this codebase is otherwise good about.

They were, for a long time, unresolvable — the numbered source they referred to
never made it into the repository, so a reader on a clean clone hit a dead
pointer at every site. `doc/dev/tuning.md` now defines them, reconstructed from
the citing sites themselves. This guard is what keeps that from decaying again,
in either direction:

  * a citation with no entry in the doc — a new label invented at a call site,
    or a doc entry renamed out from under one — is a dead pointer;
  * an entry no citation reaches is dead weight, and usually means a routine was
    rewritten and its comment dropped without anyone revisiting the finding.

It also pins the *spelling*. The citations were once written four ways
("Add-16", "Findings rule 7", "Addendum-7", "Addendum 16"), which is how a third
of them stayed invisible to the grep that was supposed to be counting them.
Two forms are canonical — `Addendum N` and `Rule N` — and the near-misses below
are rejected by name so they cannot creep back.

Usage: check_doc_citations.py [src_dir] [doc]
Exit 0 = every citation resolves and every entry is cited, 1 = otherwise.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
DOC = ROOT / 'doc/dev/tuning.md'

SUFFIXES = ('.c', '.h', '.cpp', '.hpp')

# The canonical citation, as it must appear in a comment.
CITE = re.compile(r'\b(Addendum|Rule) (\d+)\b')

# Definitions in the doc: "### Addendum 16 · …".
ENTRY = re.compile(r'^#{2,4} (Addendum|Rule) (\d+) ')

# Spellings that mean the same thing and must not come back. Each one existed in
# the tree at some point and hid its citations from a plain grep.
BAD_SPELLING = re.compile(
    r'\b(Add-\d+|Addendum-\d+|Findings rule \d+|[Rr]ule-\d+|\brule \d+)\b')


def sources(root):
    return sorted(p for p in root.rglob('*') if p.suffix in SUFFIXES)


def main(argv):
    src = Path(argv[0]) if argv else SRC
    doc = Path(argv[1]) if len(argv) > 1 else DOC

    if not src.is_dir():
        # The default path is the tree this guard exists for, so its absence
        # is a failure; an explicitly named directory may be optional.
        if not argv:
            print(f"FAIL: no such directory: {src}")
            return 1
        print(f"SKIP: no such directory: {src}")
        return 0
    if not doc.exists():
        print(f"FAIL: the citation target is missing: {doc}")
        return 1

    defined = {f"{m.group(1)} {m.group(2)}"
               for m in (ENTRY.match(l) for l in doc.read_text().splitlines()) if m}

    cited = {}        # label -> [ "file:line", ... ]
    misspelled = []   # (file:line, text)
    for p in sources(src):
        rel = p.relative_to(ROOT)
        for n, line in enumerate(p.read_text().splitlines(), 1):
            for m in CITE.finditer(line):
                cited.setdefault(f"{m.group(1)} {m.group(2)}", []).append(f"{rel}:{n}")
            for m in BAD_SPELLING.finditer(line):
                misspelled.append((f"{rel}:{n}", m.group(0)))

    fail = False

    undefined = sorted(set(cited) - defined)
    if undefined:
        fail = True
        print(f"UNDEFINED: {len(undefined)} cited label(s) have no entry in "
              f"{doc.relative_to(ROOT)}:")
        for label in undefined:
            sites = cited[label]
            print(f"    {label}  ({len(sites)} site(s)): {', '.join(sites[:4])}"
                  + (" …" if len(sites) > 4 else ""))

    uncited = sorted(defined - set(cited))
    if uncited:
        fail = True
        print(f"UNCITED: {len(uncited)} entry/entries in "
              f"{doc.relative_to(ROOT)} that no source cites:")
        for label in uncited:
            print(f"    {label}")

    if misspelled:
        fail = True
        print(f"SPELLING: {len(misspelled)} citation(s) not in canonical form "
              f"(`Addendum N` / `Rule N`):")
        for site, text in misspelled[:20]:
            print(f"    {site}: {text!r}")
        if len(misspelled) > 20:
            print(f"    … {len(misspelled) - 20} more")

    if fail:
        print()
        print("FAIL: the Addendum/Rule labels are a cross-reference vocabulary —")
        print("      a citation is only worth writing if a reader can follow it.")
        print("      Define the label in doc/dev/tuning.md, cite the orphaned")
        print("      entry or delete it, and spell citations `Addendum N` /")
        print("      `Rule N` so they stay greppable.")
        return 1

    print(f"OK: {sum(len(v) for v in cited.values())} citations across "
          f"{len(cited)} labels all resolve to {doc.relative_to(ROOT)}, "
          f"and every entry is cited.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
