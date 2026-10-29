#!/usr/bin/env python3
"""Opcode-sequence diff of one kernel between two SASS dumps (registers ignored): similarity ratio and the differing
blocks with their addresses.  python3 problems/moe_w4a16/holes/sass_diff.py <base.sass> <cand.sass> [kernel-substring]"""
import difflib
import re
import sys


def ops(path, want):
    cur, out = None, []
    for line in open(path):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        if cur and want in cur:
            m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", line)
            if m and m.group(3) != "NOP":
                out.append((m.group(3), m.group(1)))
    return out


want = sys.argv[3] if len(sys.argv) > 3 else "moe_fusedILb0"
a, b = ops(sys.argv[1], want), ops(sys.argv[2], want)
sa, sb = [x[0] for x in a], [x[0] for x in b]
sm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
blocks = [op for op in sm.get_opcodes() if op[0] != "equal"]
print("ops", len(sa), len(sb), "ratio", round(sm.ratio(), 5), "diff blocks", len(blocks))
for tag, i1, i2, j1, j2 in blocks[:40]:
    print(f"  {tag:7s} a[{i1}:{i2}] @{a[i1][1] if i1 < len(a) else '-'} ({i2 - i1})  b[{j1}:{j2}] @{b[j1][1] if j1 < len(b) else '-'} "
          f"({j2 - j1})  a:{' '.join(sa[i1:min(i2, i1 + 5)])} | b:{' '.join(sb[j1:min(j2, j1 + 5)])}")


def full(path, want):
    """(addr, text) with branch / call / BSSY targets normalized, for a register-level identical-prefix check."""
    cur, out = None, []
    for line in open(path):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            continue
        if cur and want in cur:
            m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", line)
            if m:
                t = m.group(2).strip()
                if re.match(r"(@!?U?P\w+\s+)?(BRA|BSSY|CALL|JMP|BREAK|SSY|PBK)", t):
                    t = re.sub(r"0x[0-9a-f]+", "<T>", t)
                out.append((int(m.group(1), 16), t))
    return out


fa, fb = full(sys.argv[1], want), full(sys.argv[2], want)
first = next((i for i, (x, y) in enumerate(zip(fa, fb)) if x[1] != y[1]), min(len(fa), len(fb)))
print(f"identical prefix incl. registers (targets normalized): {first} of {len(fa)} / {len(fb)} instrs "
      f"({100.0 * first / max(1, len(fa)):.1f} %), first difference @{fa[first][0]:#x}" if first < len(fa) else "identical")
if first < len(fa):
    print("   base:", fa[first][1][:90])
    print("   cand:", fb[first][1][:90])
