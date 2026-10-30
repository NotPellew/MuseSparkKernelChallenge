#!/usr/bin/env python3
"""Phase attribution of ncu SASS source exports (pure Python, no GPU; unit-tested by test_phase_attr.py).

Input : `ncu -i X.ncu-rep --page source --print-source sass --csv` (one "Kernel Name" block per profiled result, then
        the "Address","Source","Warp Stall Sampling (All Samples)",... table; see h200/spec/m1/m1_loops.py for the
        same reader on real exports, and h200/results/s8d_ncu/sec.sass.csv as a real sample).
Output: per kernel, per PHASE: warp-stall samples, share, executed warp-instructions, and
        phase_us = sample share x the kernel's CLEAN in-graph time   (label: "ncu-proportion x clean time").
        ncu's own duration is NEVER used as a time. The clean time comes from the P2 node trace (--times CSV), else
        phase_us is left empty and only shares are written.

PHASES (a SASS instruction belongs to exactly one; the rule that fired is documented in classify_block):
  load          LDG, LDGSTS (cp.async), UTMALDG / UBLKCP (TMA / bulk loads), UTMAPF, DEPBAR* / LDGDEPBAR (cp.async waits)
  smem_load     LDS, LDSM (shared -> register operand fetch)
  dequant       ALU in an MMA main loop whose opcode is in DEQUANT_CORE (LOP3, PRMT, SHF, IMAD, HMUL2, HFMA2, I2F,
                F2F, F2FP, ...). = "non-MMA conversion math inside the tensor loop"; includes address-math IMAD/SHF, so it
                is an UPPER bound for pure weight decode (CLAIMED split, not measured)
  mma           HGMMA, HMMA, IMMA, QGMMA, WARPGROUP.* (arrive, depbar = wgmma completion wait)
  compute_alu   ALU of kernels WITHOUT tensor-core instructions (gemv, elementwise, norms)
  epilogue_store  STG, STS, STSM, UTMASTG, UBLKCP.S2G, ST, STAS + the post-MMA tail (ALU / SHFL / LDS after the kernel's
                last MMA instruction: reductions and type conversion before the store)
  barrier_wait  BAR, WARPSYNC, SYNCS (mbarrier arrive / try-wait / phasechk), NANOSLEEP, MEMBAR, UCGABAR*, strong-load
                spin polls (LD*.STRONG), and every instruction of a WAIT LOOP (innermost backward-branch loop that has a
                SYNCS.PHASECHK / NANOSLEEP / strong load and no MMA, normal load or store)
  pdl_wait      ACQBULK (griddepcontrol.wait), PREEXIT (launch_dependents)
  atomics_merge RED, ATOM, ATOMG, UBLKRED, UTMAREDG, REDUX
  other         control flow, address / loop overhead, prologue, uniform datapath, everything else

Samples attribute the PC where a warp is stalled / about to issue: a warp waiting on a barrier is counted at the
instruction it is stuck on. Shares are warp-weighted, not time-weighted: producer warps idling in a wait loop add
barrier_wait samples while the consumers compute. Read the shares as "where do the resident warps spend their
cycles", and label the µs "ncu-proportion x clean time".
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

PHASES = ["load", "smem_load", "dequant", "mma", "compute_alu", "epilogue_store", "barrier_wait", "pdl_wait",
          "atomics_merge", "other"]
TENSOR = ("HGMMA", "HMMA", "IMMA", "QGMMA", "DMMA", "BMMA")
LOADS = ("LDG", "LDGSTS", "UTMALDG", "UBLKCP", "UTMAPF", "LDGDEPBAR", "DEPBAR", "LDGMC")
SMEM_LD = ("LDS", "LDSM", "LDSTS")
STORES = ("STG", "STS", "STSM", "UTMASTG", "ST", "STAS", "UTMACMDFLUSH", "UBLKPF")
ATOMICS = ("RED", "ATOM", "ATOMG", "ATOMS", "UBLKRED", "UTMAREDG", "REDUX", "REDG")
BARRIERS = ("BAR", "WARPSYNC", "SYNCS", "NANOSLEEP", "MEMBAR", "ERRBAR", "UCGABAR_ARV", "UCGABAR_WAIT", "CCTL")
PDL = ("ACQBULK", "PREEXIT")
CONTROL = ("BRA", "BRX", "BSSY", "BSYNC", "BREAK", "CALL", "RET", "EXIT", "NOP", "YIELD", "ELECT", "VOTE", "JMP",
           "BMOV", "WARPSYNC")
ALU_PURE_ADDR = ("IADD3", "LEA", "VIADD", "ISETP", "SEL", "MOV", "UIADD3", "ULEA", "UMOV", "USEL", "UISETP", "R2UR",
                 "S2UR", "S2R", "CS2R", "ULDC", "LDC", "PLOP3", "UPLOP3", "P2R", "R2P")
DEQUANT_CORE = ("LOP3", "PRMT", "SHF", "IMAD", "HMUL2", "HFMA2", "HADD2", "I2F", "I2FP", "F2F", "F2FP", "FMUL", "FFMA",
                "FADD", "F2I", "FSEL")
DIRECT = {  # base opcode -> phase for the context-free rules
    **{o: "load" for o in LOADS}, **{o: "smem_load" for o in SMEM_LD}, **{o: "mma" for o in TENSOR},
    "WARPGROUP": "mma", **{o: "epilogue_store" for o in STORES}, **{o: "atomics_merge" for o in ATOMICS},
    **{o: "barrier_wait" for o in BARRIERS}, **{o: "pdl_wait" for o in PDL},
}
STALL_PREFIX = "stall_"


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return 0.0


def opcode(src: str) -> str:
    s = re.sub(r"^\s*@!?U?P\w+\s+", "", src.strip())
    return s.split()[0] if s else ""


def base(op: str) -> str:
    return op.split(".")[0]


def opcode_args(src: str) -> str:
    """The instruction text without its guard predicate: 'ISETP.NE P0, ...'."""
    return re.sub(r"^\s*@!?U?P\w+\s+", "", src.strip())


def read_blocks(path) -> list[dict]:
    """-> [{name, hdr, rows:[(addr, src, {col: val})]}] in report order (one per profiled result)."""
    blocks, cur = [], None
    path = str(path)
    if not Path(path).exists() and Path(path + ".gz").exists():
        path += ".gz"
    import gzip
    opener = (lambda p: gzip.open(p, "rt", newline="", errors="replace")) if path.endswith(".gz") else (lambda p: open(p, newline="", errors="replace"))
    with opener(path) as f:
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


def find_loops(rows) -> list[tuple[int, int]]:
    """Backward-branch loops as (first idx, branch idx) pairs: BRA <target below its own address>."""
    idx = {a: i for i, (a, _, _) in enumerate(rows)}
    out = []
    for i, (a, src, _) in enumerate(rows):
        m = re.search(r"\bBRA\b[^0]*(0x[0-9a-f]+)", src)
        if not m:
            continue
        t = int(m.group(1), 16)
        if t < a and t in idx:
            out.append((idx[t], i))
    return sorted(set(out))


def innermost(loops):
    return [c for c in loops if not any(o != c and c[0] <= o[0] and o[1] <= c[1] for o in loops)]


def classify_block(rows) -> tuple[list[str], dict]:
    """-> (phase per row, info). Rules in priority order (documented here AND in the module docstring):
      1 wait-loop context (SYNCS.PHASECHK / NANOSLEEP / strong load, no MMA / normal load / store) -> barrier_wait
      2 context-free opcode table DIRECT (LDG..., HGMMA..., STG..., RED..., BAR / SYNCS ..., ACQBULK)
        - a LD*/LDG with .STRONG or .ACQUIRE is a spin / acquire poll -> barrier_wait
        - DEPBAR.LE gsb0 style (WARPGROUP.DEPBAR) is the wgmma wait -> mma
      3 ALU / other ops: kernel has tensor ops?
          in an MMA loop        -> dequant if base op in DEQUANT_CORE else other (address / loop overhead)
          after the last MMA    -> epilogue_store (the post-MMA tail: conversion, shuffles, reductions)
          elsewhere             -> other (prologue)
        kernel without tensor ops: control / address / uniform ops -> other, the rest -> compute_alu
    """
    n = len(rows)
    ops = [opcode(src) for _, src, _ in rows]
    bops = [base(o) for o in ops]
    has_mma = any(b in TENSOR or (b == "WARPGROUP") for b in bops)
    mma_idx = [i for i, b in enumerate(bops) if b in TENSOR]
    last_mma = max(mma_idx) if mma_idx else -1
    loops = find_loops(rows)
    inner = innermost(loops)
    phase = [None] * n
    wait_loops = mma_loops = 0
    # 1. wait loops
    for lo, hi in inner:
        body = range(lo, hi + 1)
        has_wait = any(("SYNCS" in bops[k] and "PHASECHK" in ops[k]) or bops[k] == "NANOSLEEP"
                       or (bops[k] in ("LDG", "LD") and re.search(r"STRONG|ACQUIRE", ops[k])) for k in body)
        has_work = any(bops[k] in TENSOR or bops[k] in ("STG", "RED", "ATOM", "ATOMG", "LDGSTS", "UTMALDG", "STS")
                       or (bops[k] in ("LDG",) and not re.search(r"STRONG|ACQUIRE", ops[k])) for k in body)
        if has_wait and not has_work:
            wait_loops += 1
            for k in body:
                phase[k] = "barrier_wait"
    # 1b. try-wait consumers: the stall of `SYNCS.PHASECHK ... Pn` shows at the later `@Pn / @!Pn BRA` that needs Pn
    for i, o in enumerate(ops):
        m = re.match(r"SYNCS\.PHASECHK\S*\s+(U?P\d+)\b", rows[i][1].strip().lstrip("@!").split(None, 1)[-1]
                     if rows[i][1].strip().startswith("@") else rows[i][1].strip())
        if not m:
            continue
        pr = m.group(1)
        for j in range(i + 1, min(n, i + 17)):
            g = re.match(r"\s*@!?(U?P\d+)\b", rows[j][1])
            if g and g.group(1) == pr and bops[j] in ("BRA", "BRX") and phase[j] is None:
                phase[j] = "barrier_wait"
            if re.match(rf"(ISETP|FSETP|PLOP3|UISETP|SYNCS)\S*\s+{pr}\b", opcode_args(rows[j][1])) and j != i:
                break
    mma_loop_idx = set()
    for lo, hi in loops:
        if any(bops[k] in TENSOR for k in range(lo, hi + 1)):
            mma_loops += 1
            mma_loop_idx.update(range(lo, hi + 1))
    for i in range(n):
        if phase[i] is not None:
            continue
        b, o = bops[i], ops[i]
        if b in ("LDG", "LD") and re.search(r"STRONG|ACQUIRE", o):
            phase[i] = "barrier_wait"
        elif b == "WARPGROUP" or b in TENSOR:
            phase[i] = "mma"
        elif b == "DEPBAR":
            phase[i] = "mma" if "WARPGROUP" in o else "load"      # plain DEPBAR = cp.async / scoreboard wait
        elif b in DIRECT:
            phase[i] = DIRECT[b]
        elif b == "LD":
            phase[i] = "load"
        elif b in CONTROL or b in ("BAR",):
            phase[i] = "other"
        elif has_mma:
            if i in mma_loop_idx:
                phase[i] = "dequant" if b in DEQUANT_CORE else "other"
            elif i > last_mma >= 0:
                phase[i] = "other" if b in ALU_PURE_ADDR or b.startswith("U") else "epilogue_store"
            else:
                phase[i] = "other"
        else:
            phase[i] = "other" if (b in ALU_PURE_ADDR or b.startswith("U") or b in CONTROL) else "compute_alu"
    return phase, {"n": n, "has_mma": has_mma, "n_loops": len(loops), "n_mma_loops": mma_loops,
                   "n_wait_loops": wait_loops, "last_mma": last_mma}


def stall_cols(hdr):
    return [h for h in hdr[2:] if h.startswith(STALL_PREFIX) and "(Not Issued)" not in h]


def block_table(block: dict) -> dict:
    """Phase table of one result: {phase: {samples, exec, n_static, stalls:{reason:samples}}} + totals + info."""
    rows, hdr = block["rows"], block["hdr"]
    if not rows or hdr is None:
        return {}
    phase, info = classify_block(rows)
    sc = stall_cols(hdr)
    tab = OrderedDict((p, {"samples": 0.0, "exec": 0.0, "n_static": 0, "stalls": Counter()}) for p in PHASES)
    for ph, (_, _, c) in zip(phase, rows):
        t = tab[ph]
        t["samples"] += num(c.get("Warp Stall Sampling (All Samples)"))
        t["exec"] += num(c.get("Instructions Executed"))
        t["n_static"] += 1
        for s in sc:
            t["stalls"][s[len(STALL_PREFIX):]] += num(c.get(s))
    tot_s = sum(t["samples"] for t in tab.values())
    tot_e = sum(t["exec"] for t in tab.values())
    return {"name": block["name"], "info": info, "phases": tab, "samples": tot_s, "exec": tot_e}


def kernel_short(name: str, width: int = 70) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\(.*$", "", name))[:width]


def top_stalls(stalls: Counter, k: int = 3) -> str:
    tot = sum(stalls.values())
    if tot <= 0:
        return ""
    return " ".join(f"{r}={100 * v / tot:.0f}%" for r, v in stalls.most_common(k) if v > 0)


def rows_for_block(tbl: dict, kernel_us: float | None, ctx: dict) -> list[dict]:
    out = []
    for p, t in tbl["phases"].items():
        ss = t["samples"] / tbl["samples"] if tbl["samples"] else 0.0
        es = t["exec"] / tbl["exec"] if tbl["exec"] else 0.0
        out.append({**ctx, "phase": p, "samples": round(t["samples"]), "sample_share": round(ss, 5),
                    "exec_warp_insts": round(t["exec"]), "exec_share": round(es, 5), "n_static_insts": t["n_static"],
                    "phase_us": "" if kernel_us is None else round(ss * kernel_us, 3),
                    "kernel_clean_us": "" if kernel_us is None else round(kernel_us, 3),
                    "top_stalls": top_stalls(t["stalls"]), "label": "ncu-proportion x clean time"})
    return out


ROW_COLS = ["problem", "shape", "ordinal", "kernel", "phase", "samples", "sample_share", "exec_warp_insts", "exec_share",
            "n_static_insts", "phase_us", "kernel_clean_us", "top_stalls", "label"]


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="phase table of one ncu --page source --print-source sass --csv export")
    ap.add_argument("sass_csv")
    ap.add_argument("--clean-us", type=float, default=None, help="clean time to scale with when the export holds ONE kernel")
    a = ap.parse_args(argv)
    for i, b in enumerate(read_blocks(a.sass_csv)):
        tbl = block_table(b)
        if not tbl:
            continue
        print(f"## result {i}: {kernel_short(b['name'])}  insts {tbl['info']['n']} mma_loops {tbl['info']['n_mma_loops']} "
              f"wait_loops {tbl['info']['n_wait_loops']}  samples {tbl['samples']:.0f}")
        for r in rows_for_block(tbl, a.clean_us, {}):
            if r["samples"] or r["exec_warp_insts"]:
                print(f"   {r['phase']:15s} samples {r['sample_share'] * 100:5.1f}%  exec {r['exec_share'] * 100:5.1f}%  "
                      f"{('%.2f us' % r['phase_us']) if r['phase_us'] != '' else '':>10s}  {r['top_stalls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
