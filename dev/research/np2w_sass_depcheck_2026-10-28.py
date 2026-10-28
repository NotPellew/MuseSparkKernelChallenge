# KernelLab independent SASS check of np2w skinny_tma_kernel consume-before-arrive (straight-line dataflow).
import re, sys
txt = open(sys.argv[1]).read()
REG = re.compile(r"\b(U?R\d+|U?RZ)\b")
def parse(l):
    m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
    if not m: return None
    s = m.group(2).strip(); pred = None
    if s.startswith("@"): pred, s = s.split(None, 1)
    op, _, rest = s.partition(" ")
    ops = [o.strip() for o in rest.split(",")]
    return int(m.group(1), 16), op, ops, s
ok_all = True
for f in re.split(r"\n\s*Function : ", txt)[1:]:
    name = f.split("\n", 1)[0].strip()
    if "skinny_tma" not in name: continue
    ins = [p for p in (parse(l) for l in f.split("\n")) if p]
    r = [i for i, x in enumerate(ins) if x[1].startswith("REDUX")]
    assert len(r) == 1, name
    ri = r[0]
    w0 = max(i for i in range(ri) if "TRYWAIT" in ins[i][1])
    lds = []  # (idx, dest base reg, width)
    for i in range(w0, ri):
        a, op, ops, s = ins[i]
        if op.startswith("LDS"):
            n = 4 if ".128" in op else 2 if ".64" in op else 1
            b = int(ops[0][1:]); lds.append((i, set(f"R{b+k}" for k in range(n))))
    # backward slice of REDUX source
    want = {ins[ri][2][1]}; covered = set()
    for i in range(ri - 1, w0, -1):
        a, op, ops, s = ins[i]
        dst = ops[0] if ops else None
        if dst in want and not op.startswith("LDS"):
            want |= {o for o in ops[1:] if REG.fullmatch(o.split(".")[0].strip("-|!~"))}
    for j, (i, d) in enumerate(lds):
        if d & want: covered.add(j)
    # forward: arrive address depends on REDUX dest
    taint = {ins[ri][2][0]}; arr = None
    for i in range(ri + 1, len(ins)):
        a, op, ops, s = ins[i]
        if "SYNCS.ARRIVE" in op:
            addr = re.search(r"\[(U?R\d+)", s).group(1); arr = (i, addr in taint, a); break
        srcs = set(re.findall(r"U?R\d+", " ".join(ops[1:])))
        if srcs & taint and ops: taint.add(ops[0])
        if op.startswith("LDS"): print("  LDS between REDUX and arrive!", name)
    # LDS after arrive before next branch
    after = []
    for i in range(arr[0] + 1, len(ins)):
        if ins[i][1] in ("BRA", "EXIT", "RET") or ins[i][1].startswith("BRA"): break
        if ins[i][1].startswith("LDS") and "R" in ins[i][3]: after.append(ins[i][3])
    good = len(covered) == len(lds) and arr[1] and not after and len(lds) > 0
    ok_all &= good
    print(f"{'OK ' if good else 'BAD'} lds_in_stage={len(lds)} covered={len(covered)} arrive@{arr[2]:#x} addr_dep_on_redux={arr[1]} lds_after_arrive_same_block={len(after)}  {name[:95]}")
print("ALL OK" if ok_all else "SOME BAD")
