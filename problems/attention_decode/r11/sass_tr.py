"""Transposer loop size per config: innermost backward-branch loop with >= 8 PRMT; counts per tile.
usage: python r11/sass_tr.py <k.sass>"""
import re, sys
s = open(sys.argv[1]).read()
for f in re.split(r"\n\s+Function : ", s)[1:]:
    name = f.split("\n", 1)[0].strip()
    m = re.search(r"wv9_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E", name)
    if not m: continue
    ops = [(int(a, 16), t.strip()) for a, t in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", f)]
    loops = []
    for a, t in ops:
        mm = re.search(r"BRA (?:\w+, )?0x([0-9a-f]+)", t)
        if mm and int(mm.group(1), 16) < a:
            tg = int(mm.group(1), 16)
            body = [x for x in ops if tg <= x[0] <= a]
            npr = sum(x[1].split()[0 if not x[1].startswith("@") else 1].startswith("PRMT") for x in body)
            if npr >= 8:
                loops.append((len(body), npr, tg, a, body))
    loops.sort()
    if not loops: continue
    bn = int(m.group(1))
    out = []
    for n, npr, tg, a, body in loops[:2]:
        sts = sum(" STS" in " " + x[1] for x in body)
        out.append(f"loop {n} instr, PRMT {npr}, STS {sts}")
    # per tile: if the innermost has 16 PRMT (one unit) it is the unit loop -> x units per warp
    print(f"<{','.join(m.groups())}> " + " | ".join(out))
