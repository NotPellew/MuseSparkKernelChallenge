"""CFG dataflow audit of the DFL kernels' sm_90 SASS (cuobjdump -sass output).
K1 (gated, DFL): on every path to a REDG, the last global store (STG) is followed by a full CTA barrier
(BAR.SYNC 0x0) and then MEMBAR.*.GPU.
K2 (DFL): on every path to an LDGSTS (cp.async x-ring read of inter), an acquire (LDG.E.STRONG.GPU then CCTL.IVALL)
was executed; and no LDG*.CONSTANT may follow ... (reported: count of LDG kinds).
usage: python sass_audit.py file.sass"""
import re, sys, collections

txt = open(sys.argv[1]).read()
funcs = re.split(r"\n\s*Function : ", txt)[1:]
ins_re = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);")
for f in funcs:
    name = f.split("\n", 1)[0].strip()
    m = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)", name)
    if not m:
        continue
    nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt = (int(x) for x in m.groups())
    dfc = (dss // 33554432) % 4
    ins = []
    for line in f.split("\n"):
        mm = ins_re.search(line)
        if mm:
            ins.append((int(mm.group(1), 16), mm.group(2).strip()))
    addr2i = {a: i for i, (a, _) in enumerate(ins)}
    n = len(ins)
    # successors
    succ = [[] for _ in range(n)]
    for i, (a, s) in enumerate(ins):
        op, pred = s, None
        if op.startswith("@"):
            pred, op = op.split(None, 1)
        o = op.split()[0]
        nxt = [i + 1] if i + 1 < n else []
        tm = re.findall(r"0x([0-9a-f]+)", op)
        if o == "EXIT" or o.startswith("RET"):
            succ[i] = nxt if pred is not None else []
            continue
        if o.startswith("BRA") or o.startswith("CALL"):
            t = int(tm[-1], 16) if tm else None
            tgt = [addr2i[t]] if t in addr2i else []
            cond = (pred is not None) or ("DIV" in o) or (".ANY" in o) or bool(re.match(r"BRA\S*\s+!?P\d", op)) or o.startswith("CALL")
            succ[i] = tgt + (nxt if cond else [])
            continue
        succ[i] = nxt
    kinds = collections.Counter()
    for _, s in ins:
        op = s.split(None, 1)[1] if s.startswith("@") else s
        o = op.split()[0]
        if o.startswith(("LDG", "STG", "LDGSTS", "REDG", "MEMBAR", "CCTL", "LDL", "STL", "NANOSLEEP", "ATOMG", "BAR")):
            kinds[o if not o.startswith("BAR") else ("BAR.SYNC0" if re.search(r"BAR\.SYNC(\.DEFER_BLOCKING)?\s+0x0\b", op) else o + "(named)")] += 1
    tag = f"{'K1' if gated else 'K2'} nw{nw} ks{ks} rb{rb} nt{nt8} dss{dss} minb{minb} ad{adapt} DFC{dfc}"

    def opn(s):
        op = s.split(None, 1)[1] if s.startswith("@") else s
        return op

    if gated:
        # state: 0 dirty (STG since last full BAR), 1 BAR after last STG, 2 BAR then MEMBAR.GPU after last STG
        st = [None] * n
        st[0] = 2
        work = [0]
        while work:
            i = work.pop()
            s = st[i]
            op = opn(ins[i][1])
            o = op.split()[0]
            if o.startswith("STG"):
                s = 0
            elif re.search(r"^BAR\.SYNC(\.DEFER_BLOCKING)?\s+0x0\b", op):
                s = 1 if s == 0 else s
            elif o.startswith("MEMBAR") and "GPU" in o:
                s = 2 if s == 1 else s
            for j in succ[i]:
                if st[j] is None or s < st[j]:
                    st[j] = s if st[j] is None else min(st[j], s)
                    work.append(j)
        reds = [i for i, (_, s) in enumerate(ins) if opn(s).startswith("REDG")]
        bad = [(hex(ins[i][0]), st[i]) for i in reds if st[i] != 2]
        print(f"{tag}: REDG {len(reds)} -> {'ALL ordered (STG < BAR.SYNC 0 < MEMBAR.GPU < REDG on every path)' if reds and not bad else ('no REDG' if not reds else 'UNORDERED ' + str(bad))}; {dict(kinds)}")
    else:
        # state: 0 no acquire yet, 1 acquire load seen, 2 acquire load + CCTL.IVALL seen
        st = [None] * n
        st[0] = 0
        work = [0]
        while work:
            i = work.pop()
            s = st[i]
            op = opn(ins[i][1])
            o = op.split()[0]
            if o.startswith("LDG") and "STRONG.GPU" in o and ".128" not in o:
                s = max(s, 1)
            elif o.startswith("CCTL.IVALL") and s >= 1:
                s = 2
            elif o == "ACQBULK":   # griddepcontrol.wait (DF off / board path)
                s = 3
            for j in succ[i]:
                if st[j] is None or s < st[j]:
                    st[j] = s if st[j] is None else min(st[j], s)
                    work.append(j)
        ldgsts = [i for i, (_, s) in enumerate(ins) if opn(s).startswith("LDGSTS")]
        unreached = [i for i in ldgsts if st[i] is None]
        bad = [hex(ins[i][0]) for i in ldgsts if st[i] is not None and st[i] < 2]
        nacq = sum(1 for i in ldgsts if st[i] == 3)
        print(f"{tag}: LDGSTS {len(ldgsts)} -> {'ALL after (ld.acquire+CCTL.IVALL) or ACQBULK on every path' if not bad else 'NOT ORDERED at ' + str(bad[:6]) + f' ({len(bad)})'}"
              f"{' unreached ' + str(len(unreached)) if unreached else ''}; {dict(kinds)}")
