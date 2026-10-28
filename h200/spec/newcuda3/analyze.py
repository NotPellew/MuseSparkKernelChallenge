"""Compare the SASS of two builds of the same CUDA source (13.0 vs 13.4 nvcc) produced by build_dump.py.

usage: analyze.py <dirA> <dirB> [--kernels SUBSTR,SUBSTR] [--diff KERNEL] [--top N] [--maxloop-lines N]
  <dir> is the outdir build_dump.py wrote (holds build.log + ext/ + sass/).
Pairs kernels by demangled-name-stripped symbol, prints a per-kernel table (regs, spills, instr count, class
counts), then the largest class deltas per kernel and, for --diff, a normalised side-by-side of the hot loop.
"""
import argparse
import collections
import json
import os
import re
import sys

CLASSES = [
    ("MEMBAR", ("MEMBAR",)),
    ("FENCE", ("FENCE",)),
    ("BAR", ("BAR.", "BAR")),
    ("SYNCS", ("SYNCS",)),
    ("ARRIVE", ("ARRIVE",)),
    ("LDS", ("LDS", "LDSM")),
    ("LDG", ("LDG",)),
    ("LDGSTS", ("LDGSTS", "LDGDEPBAR")),
    ("CPASYNC", ("CP.ASYNC", "CP.ASYNCCMT", "CP.ASYNCBULK", "CP.REDUCE")),
    ("LDSM", ("LDSM",)),
    ("STS", ("STS", "STSM", "ST.E")),
    ("STG", ("STG",)),
    ("HMMA", ("HMMA",)),
    ("HGMMA", ("HGMMA",)),
    ("MUFU", ("MUFU",)),
    ("MOV", ("MOV", "IMAD.MOV")),
    ("IMAD", ("IMAD",)),
    ("IADD3", ("IADD3",)),
    ("SHF", ("SHF", "LOP3", "PRMT", "SGXT")),
    ("FADD", ("FADD", "FFMA", "FMUL", "FSEL", "FSETP", "F2FP")),
    ("HADD", ("HADD2", "HFMA2", "HMUL2", "HSETP2", "HADD", "F2FP.BF16")),
    ("BRA", ("BRA", "BRX", "JMP", "EXIT", "BSSY", "BSYNC", "BMOV", "WARPSYNC", "BPT")),
    ("NOP", ("NOP",)),
    ("OTHER", ()),
]

PTXAS_RE = re.compile(r"Compiling entry function '(\S+)' for '(\S+)'")
PTXAS_FUNC = re.compile(r"Function properties for (\S+)")
PTXAS_RES = re.compile(r"Used (\d+) registers")
PTXAS_SPILL = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")


def opcode(line):
    m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
    return m.group(1) if m else None


def classify(op):
    for name, pats in CLASSES:
        if not pats:
            return "OTHER"
        for p in pats:
            if op.startswith(p):
                return name
    return "OTHER"


def parse_log(path):
    """symbol -> {regs, spill_st, spill_ld, stack, arch}"""
    out = {}
    cur = None
    for line in open(path, errors="replace"):
        line = line.rstrip()
        m = PTXAS_RE.search(line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {"arch": m.group(2)})
            continue
        m = PTXAS_FUNC.search(line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {})
            continue
        if cur:
            m = PTXAS_RES.search(line)
            if m:
                out[cur]["regs"] = int(m.group(1))
                continue
            m = PTXAS_SPILL.search(line)
            if m:
                out[cur]["stack"] = int(m.group(1))
                out[cur]["spill_st"] = int(m.group(2))
                out[cur]["spill_ld"] = int(m.group(3))
    return out


def parse_resusage(path):
    """cuobjdump -res-usage text -> (ext, symbol) -> {regs, stack, local}, plus a symbol-only fallback map.

    A symbol alone is not unique: moe_w4a16 builds the same `moe_fused<0>` into four extensions with
    different define sets (`TINY`, `TINY2`, `MID`, main), so keying by symbol lets the last one win and
    every row shows that one's registers.  `== <path/to/x.so>` lines (one per extension) scope the key.
    """
    out, bysym = {}, {}
    cur, ext = None, None
    for line in open(path, errors="replace"):
        m = re.match(r"== (\S+)", line)
        if m:
            ext = os.path.basename(os.path.dirname(m.group(1)))
            continue
        m = re.search(r"Function (\S+):", line)
        if m:
            cur = m.group(1)
            continue
        if cur:
            m = re.search(r"REG:(\d+) STACK:(\d+).*LOCAL:(\d+)", line)
            if m:
                rec = {"regs": int(m.group(1)), "stack": int(m.group(2)), "loc": int(m.group(3))}
                if ext:
                    out[(ext, cur)] = rec
                bysym[cur] = rec
    return {**bysym, **out}


def parse_sass(path):
    lines = [l for l in open(path, errors="replace").read().splitlines() if opcode(l)]
    ops = [opcode(l) for l in lines]
    counts = collections.Counter()
    for o in ops:
        counts[classify(o)] += 1
    return {"n": len(ops), "ops": ops, "counts": counts, "raw": lines}


def load(dirp, logpath=None):
    mp = os.path.join(dirp, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {"nvcc": "?"}
    lp = logpath or os.path.join(dirp, "build.log")
    raw = parse_resusage(lp)
    if not raw:
        raw = parse_log(lp)
    log = {(k[0], canon(k[1])) if isinstance(k, tuple) else canon(k): v for k, v in raw.items()}
    kernels = {}
    root = os.path.join(dirp, "sass")
    for ext in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for f in sorted(os.listdir(os.path.join(root, ext))):
            if not f.endswith(".sass"):
                continue
            sym = f[:-5]
            kernels[(ext, canon(sym))] = parse_sass(os.path.join(root, ext, f))
    return meta, log, kernels


def canon(sym):
    """strip the per-TU anon-namespace hash so the same kernel pairs across compilers"""
    s = re.sub(r"_GLOBAL__N__[0-9a-f]+_\d+_", "_GLOBAL__N__X_", sym)
    s = re.sub(r"_INTERNAL_\d+_", "_INTERNAL_X_", s)
    return s


def short(sym, n=90):
    s = re.sub(r"^_ZN\d+_GLOBAL__N__[0-9a-f_]+", "", sym)
    s = re.sub(r"^_ZN", "", s)
    return s[:n]


def mov_near(ops, target_prefixes, window=3):
    """count MOV-family instructions within +-window of each target instruction"""
    n = 0
    hits = 0
    for i, o in enumerate(ops):
        if any(o.startswith(p) for p in target_prefixes):
            hits += 1
            for j in range(max(0, i - window), min(len(ops), i + window + 1)):
                if ops[j].startswith("MOV") or ops[j].startswith("IMAD.MOV"):
                    n += 1
    return n, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("A")
    ap.add_argument("B")
    ap.add_argument("--kernels", default="")
    ap.add_argument("--diff", default="")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--json")
    ap.add_argument("--logA", default="")
    ap.add_argument("--logB", default="")
    a = ap.parse_args()
    metaA, logA, kA = load(a.A, a.logA or None)
    metaB, logB, kB = load(a.B, a.logB or None)
    print(f"A = {a.A}  nvcc {metaA['nvcc']}")
    print(f"B = {a.B}  nvcc {metaB['nvcc']}")

    def stats(key, log):
        e = log.get(key) or log.get(key[1]) or {}
        return (e.get("regs", -1),
                e.get("stack", 0) + e.get("spill_st", 0) + e.get("spill_ld", 0) + e.get("loc", 0))

    rows = []
    for key in sorted(set(kA) & set(kB)):
        sA, sB = kA[key], kB[key]
        rA, spA = stats(key, logA)
        rB, spB = stats(key, logB)
        mvA, hitsA = mov_near(sA["ops"], ("HGMMA",), a.window)
        mvB, hitsB = mov_near(sB["ops"], ("HGMMA",), a.window)
        row = {
            "ext": key[0], "sym": key[1], "short": short(key[1]),
            "nA": sA["n"], "nB": sB["n"], "d": sB["n"] - sA["n"],
            "regsA": rA, "regsB": rB, "spillA": spA, "spillB": spB,
            "movA": sA["counts"].get("MOV", 0), "movB": sB["counts"].get("MOV", 0),
            "wgmA": sA["counts"].get("HGMMA", 0), "wgmB": sB["counts"].get("HGMMA", 0),
            "nearA": mvA, "nearB": mvB,
            "clsA": dict(sA["counts"]), "clsB": dict(sB["counts"]),
        }
        rows.append(row)

    onlyA = sorted(set(kA) - set(kB))
    onlyB = sorted(set(kB) - set(kA))
    if onlyA or onlyB:
        print(f"\nkernels only in A: {len(onlyA)}, only in B: {len(onlyB)}")
        for k in onlyA[:6]:
            print(f"  A-only {k[0]}/{short(k[1])}")
        for k in onlyB[:6]:
            print(f"  B-only {k[0]}/{short(k[1])}")

    print(f"\n{'extension':34s} {'kernel':52s} {'regs':>9s} {'spill':>11s} {'instr':>13s} {'MOV':>11s} {'HGMMA±%d MOV' % a.window:>13s}")
    for r in rows:
        print(f"{r['ext'][:34]:34s} {r['short'][:52]:52s} "
              f"{r['regsA']:4d}/{r['regsB']:<4d} {r['spillA']:5d}/{r['spillB']:<5d} "
              f"{r['nA']:6d}/{r['nB']:<6d} {r['movA']:5d}/{r['movB']:<5d} {r['nearA']:5d}/{r['nearB']:<5d}")

    sel = [s for s in a.kernels.split(",") if s]
    print("\n--- instruction-class deltas (B - A), biggest first ---")
    for r in rows:
        if sel and not any(s in r["sym"] for s in sel):
            continue
        keys = set(r["clsA"]) | set(r["clsB"])
        deltas = sorted(((r["clsB"].get(k, 0) - r["clsA"].get(k, 0), k) for k in keys), key=lambda t: -abs(t[0]))
        deltas = [(d, k) for d, k in deltas if d]
        if not deltas:
            print(f"{r['short'][:60]:60s} identical class counts")
            continue
        txt = " ".join(f"{k}{d:+d}" for d, k in deltas[:a.top])
        print(f"{r['short'][:60]:60s} {txt}")

    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
        print(f"\nwrote {a.json}")

    if a.diff:
        for r in rows:
            if a.diff.lower() not in r["sym"].lower():
                continue
            sym = r["sym"]
            ext = r["ext"]
            A = kA[(ext, sym)]
            B = kB[(ext, sym)]
            print(f"\n=== normalised diff {ext}/{short(sym,120)}  (A {A['n']} instrs, B {B['n']})")
            na = [re.sub(r"/\*[0-9a-f]{4,}\*/", "", l).strip() for l in A["raw"]]
            nb = [re.sub(r"/\*[0-9a-f]{4,}\*/", "", l).strip() for l in B["raw"]]
            import difflib
            d = list(difflib.unified_diff(na, nb, "13.0", "13.4", n=2, lineterm=""))
            print("\n".join(d[:400]))
            if len(d) > 400:
                print(f"... ({len(d) - 400} more diff lines)")


if __name__ == "__main__":
    main()
