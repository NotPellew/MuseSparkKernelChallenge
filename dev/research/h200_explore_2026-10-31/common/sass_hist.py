#!/usr/bin/env python3
"""Per-function SASS opcode histogram from `cuobjdump -sass` text (stdin or file). Shared by all XP preflights/gates.

  python3 -I sass_hist.py FILE.sass            -> JSON {mangled_name: {opcode_base: count, "_total": n}}
Opcode base = first dotted token (IMAD.MOV.U32 -> IMAD.MOV; LDG.E.128.CONSTANT -> LDG). A few opcodes keep the first two
tokens when the second changes the pipe (IMAD.MOV, IMAD.U32, IMAD.WIDE, LDG.E.128).
"""
import json
import re
import sys

FUN = re.compile(r"^\s*Function\s*:\s*(\S+)")
INS = re.compile(r"^\s*/\*[0-9a-f]{4}\*/\s+(@!?U?P[0-9T]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)\b")


def opkey(op: str) -> str:
    parts = op.split(".")
    base = parts[0]
    if base == "IMAD" and len(parts) > 1 and parts[1] in ("MOV", "WIDE", "U32", "IADD", "SHL", "X"):
        return "IMAD." + parts[1]
    if base == "LDG":
        return "LDG." + ".".join(p for p in parts[1:] if p in ("E", "128", "64", "32", "CONSTANT"))
    return base


def parse(text: str) -> dict:
    out, cur = {}, None
    for line in text.splitlines():
        m = FUN.match(line)
        if m:
            cur = out.setdefault(m.group(1), {})
            continue
        if cur is None:
            continue
        m = INS.match(line)
        if m:
            k = opkey(m.group(2))
            cur[k] = cur.get(k, 0) + 1
            cur["_total"] = cur.get("_total", 0) + 1
    return out


if __name__ == "__main__":
    txt = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    json.dump(parse(txt), sys.stdout, indent=1, sort_keys=True)
    print()
