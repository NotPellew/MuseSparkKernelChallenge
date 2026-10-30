#!/usr/bin/env python3
"""M1 post-processor: ncu `--page source --print-source sass --csv` export(s) -> instruction mix + warp-stall breakdown of the
consumer stage loop(s) of one moe_fused result per block.

  python3 m1_loops.py LABEL=sass.csv [LABEL=sass.csv ...] [--top 8] > table.txt

A "stage loop" = an innermost backward-branch loop (BRA to a lower address) that contains tensor-core instructions
(HGMMA / HMMA) and no other such loop. Stage loops of one kernel are pooled (sum of the per-instruction columns), the
static mix is reported for the largest-sample loop. Columns used (ncu source page): "Instructions Executed" (warp-level),
"Warp Stall Sampling (All Samples)" and stall_<reason> (samples by reason; 'selected' = the issue samples).
Static reference: dev/research/moe_math_2026-10-30/sass_loops.py (324-instr stage loop: 64 HMUL2, 16 HGMMA, 16 PRMT, 80 LOP3,
53 IMAD, 33 SHF, 8 LDS = 15.4 vector ops/word with 16 words per iteration).
"""
import csv
import re
import sys
from collections import Counter, OrderedDict

TENSOR = ("HGMMA", "HMMA", "IMMA", "DMMA")
VEC = ("LOP3", "PRMT", "SHF", "IMAD", "HMUL2")          # the 15.4-ops-per-word definition
INTX = ("LOP3", "PRMT", "SHF", "IMAD", "LEA", "IADD3", "VIADD", "SEL", "ISETP", "I2F", "F2I")
CATS = OrderedDict([
    ("HGMMA/HMMA", TENSOR), ("HMUL2", ("HMUL2",)), ("LOP3", ("LOP3",)), ("PRMT", ("PRMT",)), ("SHF", ("SHF",)),
    ("IMAD", ("IMAD",)), ("LEA/IADD3/VIADD", ("LEA", "IADD3", "VIADD")), ("LDS/LDSM", ("LDS", "LDSM")),
    ("WARPGROUP", ("WARPGROUP",)), ("SYNCS(mbar)", ("SYNCS",)), ("uniform(U*)", None), ("BRA/branch", ("BRA", "BRX", "BSSY", "BSYNC")),
])


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def opcode(src):
    s = re.sub(r"^\s*@!?U?P\w+\s+", "", src.strip())
    return s.split()[0] if s else ""


def base(op):
    return op.split(".")[0]


def read_blocks(path):
    """-> list of (kernel name, header list, rows) ; rows = [(addr:int, src, {col: value})]"""
    blocks, cur = [], None
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r:
                continue
            if r[0] == "Kernel Name":
                cur = {"name": r[1] if len(r) > 1 else "?", "hdr": None, "rows": []}
                blocks.append(cur)
            elif r[0] == "Address":
                if cur is None:
                    cur = {"name": "?", "hdr": None, "rows": []}
                    blocks.append(cur)
                cur["hdr"] = r
            elif cur is not None and cur["hdr"] is not None and r[0].startswith("0x") and len(r) >= 2:
                try:
                    a = int(r[0], 16)
                except ValueError:
                    continue
                cur["rows"].append((a, r[1], {h: v for h, v in zip(cur["hdr"][2:], r[2:])}))
    return blocks


def find_loops(rows):
    idx = {a: i for i, (a, _, _) in enumerate(rows)}
    loops = []
    for i, (a, src, _) in enumerate(rows):
        m = re.search(r"\bBRA\b[^0]*(0x[0-9a-f]+)", src)
        if not m:
            continue
        t = int(m.group(1), 16)
        if t < a and t in idx:
            loops.append((idx[t], i))
    return loops


def stage_loops(rows):
    cand = []
    for lo, hi in find_loops(rows):
        if any(base(opcode(rows[k][1])) in TENSOR for k in range(lo, hi + 1)):
            cand.append((lo, hi))
    cand = sorted(set(cand))
    inner = [c for c in cand if not any(o != c and c[0] <= o[0] and o[1] <= c[1] for o in cand)]
    return inner


def stall_cols(hdr):
    return [h for h in hdr[2:] if h.startswith("stall_") and "(Not Issued)" not in h]


def summarize(rows, hdr, rng):
    """rng: list of (lo, hi) index ranges (pooled). -> dict"""
    sc = stall_cols(hdr)
    mix_s, mix_d = Counter(), Counter()
    stall = Counter()
    samples = execd = 0.0
    per_op = {}
    idxs = sorted({k for lo, hi in rng for k in range(lo, hi + 1)})   # union: overlapping loops are not double counted
    if True:
        for k in idxs:
            _, src, c = rows[k]
            op = base(opcode(src))
            cat = None
            for name, ops in CATS.items():
                if ops is not None and op in ops:
                    cat = name
            if cat is None:
                cat = "uniform(U*)" if op.startswith("U") or op in ("R2UR", "S2UR") else "other"
            ex = num(c.get("Instructions Executed"))
            sm = num(c.get("Warp Stall Sampling (All Samples)"))
            mix_s[cat] += 1
            mix_d[cat] += ex
            samples += sm
            execd += ex
            for s in sc:
                stall[s[6:]] += num(c.get(s))
            d = per_op.setdefault(op, Counter())
            d["n"] += 1
            d["exec"] += ex
            d["samples"] += sm
            for s in sc:
                d["st_" + s[6:]] += num(c.get(s))
    return {"mix_s": mix_s, "mix_d": mix_d, "stall": stall, "samples": samples, "exec": execd, "per_op": per_op,
            "n": len(idxs)}


CLASSES = [("WEIGHT_WAIT (SYNCS/mbarrier + spin BRA/BSSY/BSYNC/NANOSLEEP)", ("SYNCS", "BRA", "BRX", "BSSY", "BSYNC", "NANOSLEEP", "BAR", "WARPSYNC", "ELECT")),
           ("TENSOR (HGMMA/HMMA/WARPGROUP)", ("HGMMA", "HMMA", "WARPGROUP")),
           ("SMEM (LDS/LDSM/STS)", ("LDS", "LDSM", "STS")),
           ("ALU_ISSUE (HMUL2, int/logic, address, uniform, other)", None)]


def classify(per_op):
    out = Counter()
    for op, d in per_op.items():
        for name, ops in CLASSES:
            if ops is None or op in ops:
                out[name] += d["samples"]
                break
    return out


def fmt_stall(stall, total, top=7):
    tot = sum(stall.values()) or 1.0
    return "  ".join(f"{k}={100 * v / tot:.1f}%" for k, v in stall.most_common(top) if v > 0)


def report(label, path, top):
    out = []
    for bi, b in enumerate(read_blocks(path)):
        rows, hdr = b["rows"], b["hdr"]
        if not rows or hdr is None:
            continue
        name = re.sub(r"\(.*", "", b["name"])[:90]
        loops = stage_loops(rows)
        allr = [(0, len(rows) - 1)]
        k = summarize(rows, hdr, allr)
        out.append(f"## {label} result {bi}: {name}   SASS {len(rows)} instr, warp-instr executed {k['exec']:.4g}, stall samples {k['samples']:.4g}")
        out.append(f"   whole kernel stalls: {fmt_stall(k['stall'], k['samples'])}")
        if not loops:
            out.append("   NO tensor-core loop found (no backward BRA enclosing HGMMA/HMMA)")
            continue
        per = [(summarize(rows, hdr, [lp]), lp) for lp in loops]
        pooled = summarize(rows, hdr, loops)
        per.sort(key=lambda x: -x[0]["samples"])
        big, (lo, hi) = per[0]
        sizes = Counter(hi - lo + 1 for _, (lo, hi) in per)
        out.append(f"   stage loops: {len(loops)} (sizes {dict(sizes)}); pooled: {pooled['samples']:.4g} samples = "
                   f"{100 * pooled['samples'] / max(k['samples'], 1):.1f}% of kernel, {pooled['exec']:.4g} warp-instr = "
                   f"{100 * pooled['exec'] / max(k['exec'], 1):.1f}% of kernel")
        hm = big["mix_s"]["HMUL2"] or 1
        words = hm / 4.0
        vec = sum(big["mix_s"][c] for c in ("HMUL2", "LOP3", "PRMT", "SHF", "IMAD"))
        out.append(f"   largest loop [{lo}..{hi}] {hi - lo + 1} instr: static  " +
                   " ".join(f"{c}:{int(v)}" for c, v in big["mix_s"].most_common()) +
                   f"\n      vector ops (LOP3+PRMT+SHF+IMAD+HMUL2) = {vec}, words = HMUL2/4 = {words:g}, vector ops/word = {vec / words:.2f}"
                   f"; HGMMA/word = {big['mix_s']['HGMMA/HMMA'] / words:.2f}; LDS/word = {big['mix_s']['LDS/LDSM'] / words:.2f}")
        dyn = pooled["mix_d"]
        tdyn = sum(dyn.values()) or 1
        out.append("   pooled dynamic mix (warp-instr executed, % of loop): " +
                   "  ".join(f"{c}={100 * v / tdyn:.1f}%" for c, v in dyn.most_common() if v > 0))
        out.append(f"   pooled loop stalls (% of loop samples): {fmt_stall(pooled['stall'], pooled['samples'], 9)}")
        cl = classify(pooled["per_op"])
        ct = sum(cl.values()) or 1.0
        out.append("   loop stall samples by opcode class: " + "  |  ".join(f"{n.split(' (')[0]} {100 * cl[n] / ct:.1f}%" for n, _ in CLASSES))
        po = sorted(pooled["per_op"].items(), key=lambda kv: -kv[1]["samples"])[:top]
        out.append("   top opcodes in the loop by stall samples (n static, % loop samples, dominant reasons):")
        for op, d in po:
            reasons = Counter({k[3:]: v for k, v in d.items() if k.startswith("st_")})
            out.append(f"      {op:10s} n={int(d['n']):4d}  {100 * d['samples'] / max(pooled['samples'], 1):5.1f}%   {fmt_stall(reasons, d['samples'], 4)}")
        out.append("")
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 8
    args = [a for a in args if "=" in a]
    for a in args:
        label, path = a.split("=", 1)
        print("\n".join(report(label, path, top)))


if __name__ == "__main__":
    main()
