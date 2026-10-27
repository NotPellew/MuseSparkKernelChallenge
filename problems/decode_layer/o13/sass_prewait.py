"""Pre-wait inventory (address order, a necessary complement to the CFG audits): for every moe_gemm in a sm_90 SASS dump,
the global loads/cp.asyncs that precede the first ACQBULK (griddepcontrol.wait) in code order and, for DFL K2s, the first
acquire poll (LDG.E.STRONG.GPU). Predecessor outputs the kernel reads: K1 = x (the pre-expert norm, cp.async LDGSTS) and
ids (routing, complete before the norm: LDG.E.CONSTANT is fine); K2 = inter (LDGSTS only) and ids. W loads are weights.
usage: sass_prewait.py file.sass"""
import re, sys, collections
txt = open(sys.argv[1]).read()
for f in re.split(r"\n\s*Function : ", txt)[1:]:
    name = f.split("\n", 1)[0].strip()
    m = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)", name)
    if not m:
        continue
    nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt = (int(x) for x in m.groups())
    ins = []
    for line in f.split("\n"):
        mm = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", line)
        if mm:
            s = mm.group(2).strip()
            if s.startswith("@"):
                s = s.split(None, 1)[1]
            ins.append((int(mm.group(1), 16), s.split()[0]))
    dfc = (dss // 33554432) % 4
    first = [i for i, (_, o) in enumerate(ins) if o.startswith("ACQBULK")]
    poll = [i for i, (_, o) in enumerate(ins) if o.startswith("LDG.E.STRONG")]
    cut = min(first + poll) if (first or poll) else len(ins)
    c = collections.Counter(o for _, o in ins[:cut] if o.startswith(("LDG", "STG", "RED", "ATOM")))
    kind = ("K1" if gated else "K2") + f" nw{nw} ks{ks} rb{rb} nt{nt8} ad{adapt} dss{dss} DFC{dfc}"
    print(f"{kind}: first ACQBULK @{hex(ins[first[0]][0]) if first else '-'} first STRONG poll @{hex(ins[poll[0]][0]) if poll else '-'}"
          f" | before the first of them: {dict(c)}")
