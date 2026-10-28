# KernelLab: CFG-aware check that no shared-memory load (LDS/LDSM) is still in flight when an mbarrier arrive issues,
# for every sk2_kernel instantiation in a cuobjdump -sass dump. Unlike preflight.inflight_at_arrive (one basic block,
# reset at branch targets, register-read heuristic) this follows every CFG path (branches, loops, CALL/RET) and uses
# the scoreboard bits of the Hopper control word (hi word bits 41..63: stall 4, yield 1, wbar 3, rbar 3, wait 6).
#   L1 (strict): a load is done only once a later instruction on the path waits on the load's write scoreboard.
#   L2 (fence-aware): additionally, every load issued before a MEMBAR is done once the MEMBAR's own scoreboard
#       is waited on (NVIDIA lowers fence.proxy.async.shared::cta to MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S).
# A hazard is an L2 hit (load in flight at an arrive). L1 hits are listed for information only.
# usage: python3 sk2_xblock_war_2026-10-28.py <dump.sass> [function-substring]
import re, sys, collections
txt = open(sys.argv[1]).read()
want = sys.argv[2] if len(sys.argv) > 2 else "sk2_kernel"
LINE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\*\s*0x([0-9a-f]{16})\s*\*/\s*\n\s*/\*\s*0x([0-9a-f]{16})\s*\*/")
TGT = re.compile(r"\b(?:BRA|CALL\.REL(?:\.NOINC)?|BRA\.U\.ANY|BRA\.U|BRA\.DIV)\b[^0-9]*?(0x[0-9a-f]+)")

def ctrl(hi):
    c = hi >> 41
    return {"stall": c & 15, "wbar": (c >> 5) & 7, "rbar": (c >> 8) & 7, "wait": (c >> 11) & 63}

def parse(body):
    ins = []
    for m in LINE.finditer(body):
        raw = m.group(2).strip()
        pred = None
        if raw.startswith("@"):
            pred, raw = raw.split(None, 1)
        op = raw.split(None, 1)[0]
        ins.append({"addr": int(m.group(1), 16), "op": op, "pred": pred, "text": (pred + " " if pred else "") + raw,
                    "c": ctrl(int(m.group(4), 16))})
    return ins

def analyze(ins):
    idx = {x["addr"]: i for i, x in enumerate(ins)}
    calls = [i for i, x in enumerate(ins) if x["op"].startswith("CALL")]
    rets = [i + 1 for i in calls if i + 1 < len(ins)]
    def succ(i):
        x = ins[i]; op = x["op"]; out = []
        m = TGT.search(x["text"])
        uncond = x["pred"] is None or x["pred"] in ("@PT",)
        if op.startswith("BRA") or op.startswith("CALL"):
            if m and int(m.group(1), 16) in idx: out.append(idx[int(m.group(1), 16)])
            if op.startswith("CALL") or not uncond:
                if not op.startswith("CALL") and i + 1 < len(ins): out.append(i + 1)
            return out
        if op.startswith("EXIT") or op == "PREEXIT" and False:
            return [] if uncond else [i + 1]
        if op.startswith("RET"):
            return rets if True else []
        return [i + 1] if i + 1 < len(ins) else []
    # state: frozenset of (load_index, sb, mode) where mode 'S' = strict tracking; loads issued before a MEMBAR m also
    # carry a membar tag so that waiting on the MEMBAR's sb clears them in L2.
    # Represent pending load as (li, sb, frozenset(membar_sbs_after_it)).
    IN = collections.defaultdict(frozenset)
    IN[0] = frozenset(); seen = {0}
    work = [0]
    hits1, hits2 = collections.defaultdict(set), collections.defaultdict(set)
    while work:
        i = work.pop()
        st = set(IN[i]); x = ins[i]; c = x["c"]
        # 1) this instruction's wait mask
        if c["wait"]:
            nst = set()
            for (li, sb, msbs, done2) in st:
                if c["wait"] >> sb & 1: continue          # load complete (L1 and L2)
                if not done2 and any(c["wait"] >> m & 1 for m in msbs): done2 = True
                nst.add((li, sb, msbs, done2))
            st = nst
        op = x["op"]
        if op.startswith("DEPBAR"):
            m = re.search(r"SB(\d),\s*(0x)?([0-9a-f]+)", x["text"])
            if m and int(m.group(3), 16) == 0: st = {p for p in st if p[1] != int(m.group(1))}
        if op.startswith("MEMBAR"):
            sbm = c["rbar"] if c["rbar"] != 7 else c["wbar"]
            st = {(li, sb, (msbs | {sbm}) if sbm != 7 else msbs, done2 or sbm == 7) for (li, sb, msbs, done2) in st}
        if "ARRIVE" in op:
            for (li, sb, msbs, done2) in st:
                hits1[i].add(li)
                if not done2: hits2[i].add(li)
        if op.startswith("LDS") or op.startswith("LDSM"):
            if c["wbar"] != 7: st.add((i, c["wbar"], frozenset(), False))
        st = frozenset(st)
        for s in succ(i):
            new = IN[s] | st
            if s not in seen or new != IN[s]:
                IN[s] = new; seen.add(s); work.append(s)
    return hits1, hits2

tot = {"fn": 0, "arr": 0, "h1": 0, "h2": 0}
for ch in re.split(r"^\s*Function :\s+", txt, flags=re.M)[1:]:
    name, _, body = ch.partition("\n")
    if want not in name: continue
    ins = parse(body)
    h1, h2 = analyze(ins)
    narr = sum("ARRIVE" in x["op"] for x in ins); nl = sum(x["op"].startswith("LDS") for x in ins)
    tot["fn"] += 1; tot["arr"] += narr; tot["h1"] += sum(map(len, h1.values())); tot["h2"] += sum(map(len, h2.values()))
    print(f"{'HAZARD' if h2 else 'clean '} L1={sum(map(len, h1.values())):>3} L2={sum(map(len, h2.values())):>2} "
          f"arrives={narr:>2} shloads={nl:>3} instr={len(ins):>5}  {name.strip()[:110]}")
    for tag, h in (("L2", h2), ("L1", h1)):
        if tag == "L1" and "-v" not in sys.argv: continue
        for i, ls in sorted(h.items()):
            print(f"    {tag} arrive @{ins[i]['addr']:#06x} {ins[i]['text'][:60]}")
            for li in sorted(ls): print(f"        load @{ins[li]['addr']:#06x} {ins[li]['text'][:60]}  sb{ins[li]['c']['wbar']}")
print(f"TOTAL functions={tot['fn']} arrives={tot['arr']} L1_pairs={tot['h1']} L2_pairs={tot['h2']}")
