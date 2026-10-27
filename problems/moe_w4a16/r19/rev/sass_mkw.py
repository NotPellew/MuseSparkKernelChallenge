"""SASS audit of an mkw kernel (sm_90a cuobjdump -sass of one function): (1) every ACQBULK (griddepcontrol.wait) with
the LDGSTS before / after it in straight-line order (wfirst prologues: weight LDGSTS (stage offset >= XB) before, x
LDGSTS (offset < XB) after); (2) every EXIT with the nearest preceding ACQBULK / branch (exit wait under a.pdlx).
usage: python sass_mkw.py <file.sass> <XB bytes> <STB bytes>"""
import re, sys
L = open(sys.argv[1]).read().splitlines()
XB, STB = int(sys.argv[2]), int(sys.argv[3])
ins = []
for l in L:
    m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s*(.*?);', l)
    if m:
        ins.append((int(m.group(1), 16), m.group(2).strip()))
def kind(t):
    m = re.search(r'LDGSTS\S*\s+\[(R\d+)(?:\+(0x[0-9a-f]+))?\]', t)
    if not m:
        return None
    off = int(m.group(2), 16) if m.group(2) else 0
    return "W" if (off % STB) >= XB else "x"
acq = [i for i, (_, t) in enumerate(ins) if "ACQBULK" in t]
print(f"{len(ins)} instructions, {len(acq)} ACQBULK, {sum(1 for _, t in ins if re.search(r'\bEXIT\b', t))} EXIT")
for i in acq:
    before = [kind(t) for _, t in ins[max(0, i - 60):i] if kind(t)]
    after = [kind(t) for _, t in ins[i + 1:i + 60] if kind(t)]
    # straight-line block after: stop at first BRA
    blk = []
    for _, t in ins[i + 1:i + 80]:
        if kind(t):
            blk.append(kind(t))
        if t.startswith("BRA") or re.match(r'@!?U?P\d+ BRA', t):
            blk.append("|BRA")
            break
    print(f"ACQBULK @{ins[i][0]:#x}: 60 before: {''.join(before)} | after (to first branch): {''.join(blk)}")
for i, (a, t) in enumerate(ins):
    if re.search(r'\bEXIT\b', t):
        prev = [f"{ins[j][0]:#x}:{ins[j][1][:40]}" for j in range(max(0, i - 4), i)]
        print(f"EXIT @{a:#x} '{t}' preceded by: {' ; '.join(prev)}")
