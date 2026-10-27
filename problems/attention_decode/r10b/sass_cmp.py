"""Compare one function's SASS between two cuobjdump -sass dumps (addresses/encodings stripped).
usage: python r10b/sass_cmp.py A.sass funcA B.sass funcB  (func = mangled-name substring; exact match preferred)"""
import re, sys, difflib


def funcs(path):
    out, cur, name = {}, None, None
    for line in open(path):
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            name = m.group(1); cur = out.setdefault(name, []); continue
        if cur is None: continue
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\*", line)
        if m:
            ins = m.group(1)
            ins = re.sub(r"`\(\.L_x_\d+\)", "L", ins)
            ins = re.sub(r"0x[0-9a-f]+", "#", ins) if "--loose" in sys.argv else ins
            cur.append(ins)
    return out


def pick(d, f):
    if f in d: return f, d[f]
    c = [k for k in d if f in k]
    assert len(c) == 1, (f, c)
    return c[0], d[c[0]]


A, fa, B, fb = sys.argv[1:5]
na, a = pick(funcs(A), fa)
nb, b = pick(funcs(B), fb)
print(na, len(a), "|", nb, len(b))
if a == b:
    print("IDENTICAL")
else:
    d = list(difflib.unified_diff(a, b, lineterm="", n=1))
    print("DIFF lines:", sum(1 for x in d if x[:1] in "+-") - 2)
    print("\n".join(d[:80]))
