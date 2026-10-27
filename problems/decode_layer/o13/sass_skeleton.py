"""Memory/sync skeleton of every moe kernel's sm_90 SASS (cuobjdump -sass): the ordered list of the instructions that move
data between CTAs or order it (LDG*/LDGSTS/STG/RED*/ATOM*/MEMBAR/CCTL/BAR/ACQBULK/PREEXIT/NANOSLEEP, with their full
modifiers, branches included), addresses and register names stripped. Two builds whose skeleton of a function is equal
have the same load/store/fence/wait order on every path, so an ordering audit of one holds for the other (the ALU ops
between them can differ, e.g. r17's dequant vs r18's L13 dequant).
usage: sass_skeleton.py a.sass b.sass  -> per function in a (matched by name): SAME / DIFF with the first differing index"""
import re, sys

KEEP = ("LDG", "STG", "LDGSTS", "LDGDEPBAR", "DEPBAR", "RED", "ATOM", "MEMBAR", "CCTL", "BAR", "ACQBULK", "PREEXIT", "NANOSLEEP",
        "BRA", "EXIT", "WARPSYNC", "SYNCS", "ERRBAR", "CGAERRBAR", "FENCE", "UBLKCP", "UBLKRED", "LDSM")


def funcs(path):
    t = open(path).read()
    parts = re.split(r"\n\s*Function : (\S+)\n", t)
    out = {}
    for i in range(1, len(parts), 2):
        ins = []
        for line in parts[i + 1].split("\n"):
            m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
            if not m:
                continue
            s = m.group(1).strip()
            pred = ""
            if s.startswith("@"):
                pred, s = s.split(None, 1)
                pred = "@P "
            op = s.split()[0]
            if op.startswith(KEEP):
                ins.append(pred + op + (" ." if op.startswith("BRA") else ""))
        out[parts[i]] = ins
    return out


a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
for k, v in a.items():
    w = b.get(k)
    if w is None:
        print("MISSING", len(v), k[:90])
        continue
    if v == w:
        print("SAME   ", len(v), k[:90])
    else:
        i = next((i for i, (x, y) in enumerate(zip(v, w)) if x != y), min(len(v), len(w)))
        print(f"DIFF    {len(v)} vs {len(w)} first diff at {i}: {v[i:i+3]} vs {w[i:i+3]}", k[:90])
