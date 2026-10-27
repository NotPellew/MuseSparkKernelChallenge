"""Path-sensitive K2 audit (review r18): for every DFL K2 (DFC 2) in the sm_90 SASS, assume a DF launch (dflow != 0)
and prune branches on predicates proven == (dflow != 0) [ULDC URk, c[0x0][0x2d0]; ISETP.NE.AND Pn, PT, RZ, URk, PT].
Must-analysis: on every path from entry to every LDGSTS (x ring reads of inter), a strong .GPU load followed by
CCTL.IVALL has executed. Also reports ACQBULK reachability under dflow != 0 (should be none) and LDG...CONSTANT
counts. usage: python sass_audit_k2.py file.sass"""
import re, sys
txt = open(sys.argv[1]).read()
ins_re = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?);")
for f in re.split(r"\n\s*Function : ", txt)[1:]:
    name = f.split("\n", 1)[0].strip()
    m = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)", name)
    if not m:
        continue
    nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt = (int(x) for x in m.groups())
    if gated or (dss // 33554432) % 4 == 0:
        continue
    ins = [(int(mm.group(1), 16), mm.group(2).strip()) for line in f.split("\n") for mm in [ins_re.search(line)] if mm]
    a2i = {a: i for i, (a, _) in enumerate(ins)}
    n = len(ins)
    def split(s):
        pred = None
        if s.startswith("@"):
            pred, s = s.split(None, 1)
        o = s.split()[0]
        ops = [x.strip() for x in s[len(o):].split(",")]
        return pred, o, ops, s
    # state: (acq 0/1/2, frozenset dflow-URs, frozenset dflow-preds); merge = (min, intersection, intersection)
    st = [None] * n
    st[0] = (0, frozenset(), frozenset())
    work = [0]
    def push(j, s):
        old = st[j]
        new = s if old is None else (min(old[0], s[0]), old[1] & s[1], old[2] & s[2])
        if new != old:
            st[j] = new
            work.append(j)
    acqbulk_reach = []
    while work:
        i = work.pop()
        acq, urs, ps = st[i]
        pred, o, ops, s = split(ins[i][1])
        nxt = [i + 1] if i + 1 < n else []
        # transfer
        if o.startswith("LDG") and "STRONG.GPU" in o and ".128" not in o:
            acq = max(acq, 1)
        elif o.startswith("CCTL.IVALL") and acq >= 1:
            acq = 2
        if o == "ACQBULK":
            acqbulk_reach.append(hex(ins[i][0]))
        dests = set(ops[:2]) if o.startswith(("ISETP", "PLOP3", "FSETP", "DSETP", "UISETP", "UPLOP3", "LOP3", "ULOP3")) else set(ops[:1])
        if pred is None and o.startswith("ULDC") and ops[1] == "c[0x0][0x2d0]":
            urs = urs | {ops[0]}
        else:
            urs = frozenset(u for u in urs if u not in dests)
        ps = frozenset(p for p in ps if p not in dests)
        if pred is None and o == "ISETP.NE.AND" and ops[1] == "PT" and ops[2] == "RZ" and ops[3] in urs and ops[4] == "PT":
            ps = ps | {ops[0]}
        ns = (acq, urs, ps)
        if o == "EXIT" or o.startswith("RET"):
            succ = nxt if pred is not None else []
        elif o.startswith("BRA") or o.startswith("CALL"):
            tm = re.findall(r"0x([0-9a-f]+)", s)
            t = int(tm[-1], 16) if tm else None
            tgt = [a2i[t]] if t in a2i else []
            if pred is not None and pred.lstrip("@!") in ps:
                taken = not pred.startswith("@!")   # @Pn: Pn true under dflow -> taken; @!Pn -> never
                succ = tgt if taken else nxt
            else:
                cond = (pred is not None) or ("DIV" in o) or (".ANY" in o) or bool(re.match(r"BRA\S*\s+!?U?P\d", s)) or o.startswith("CALL")
                succ = tgt + (nxt if cond else [])
        else:
            succ = nxt
        for j in succ:
            push(j, ns)
    ldgsts = [i for i, (_, s) in enumerate(ins) if split(s)[1].startswith("LDGSTS")]
    bad = [hex(ins[i][0]) for i in ldgsts if st[i] is not None and st[i][0] < 2]
    unr = sum(1 for i in ldgsts if st[i] is None)
    nc = sum(1 for _, s in ins if split(s)[1].startswith("LDG") and "CONSTANT" in split(s)[1])
    print(f"K2 k{ks}r{rb}{'a' if adapt else 'n'}{nt8} dss{dss}: LDGSTS {len(ldgsts)} (unreached under dflow {unr}) -> "
          f"{'ALL after strong-load+CCTL.IVALL' if not bad else 'NOT ORDERED ' + str(bad[:6])}; ACQBULK reachable under dflow: {acqbulk_reach or 'none'}; LDG.CONSTANT {nc}")
