#!/usr/bin/env python3
"""XP1 v3 strict analysis (v2 + review repairs: drift AND, distinct numerics/SASS identities, recomputed SASS file hashes) + verdict (rule fixed in XP1V3_PREREG.md before any v2 data). CPU only.
  python3 xp1v2_analyze.py RESULTS_DIR [--sm 1830 --mem 3201]  ->  verdict.json, xp1v3_cells.csv, xp1v3_report.md; last stdout line `XP1V3 VERDICT <NAME> ...`
Exit 0 = a verdict (ALU9_HIDDEN / ALU9_MIXED / ALU9_EXPOSED), 3 = INVALID. EVERY missing / malformed / non-finite / short / unmatched item is INVALID.
Nothing is rounded before a comparison. Thresholds are the v1 numbers, unchanged, and are not recoverable after data."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xp1_v2"))
import xp1v2_common as c  # noqa: E402

xc, x1 = c.xc, c.x1


def jload(p: Path, errs: list, what: str):
    try:
        return json.loads(Path(p).read_text())
    except Exception as e:  # noqa: BLE001
        errs.append(f"{what}: cannot read {Path(p).name} ({type(e).__name__})")
        return None


def cls(lo, hi):
    if hi <= c.HIDE_TH:
        return "HIDDEN"
    if lo > c.HIDE_TH:
        return "EXPOSED"
    return "AMBIG"


def ci(vals):
    lo, hi = xc.percentile_ci(vals)
    return statistics.median(vals), lo, hi


def check_block(d, b, errs):
    """Strict schema of raw_B*.json. Returns True when it is safe to do arithmetic on it."""
    ok = True
    if d.get("block") != b or d.get("reps") != c.REPS:
        errs.append(f"B{b}: block/reps metadata {d.get('block')}/{d.get('reps')}")
        ok = False
    sz = d.get("sizes", {})
    if list(sz.keys()) != [s for s, _ in c.SIZES] and sorted(sz) != sorted(s for s, _ in c.SIZES):
        errs.append(f"B{b}: size inventory {sorted(sz)}")
        return False
    for s, nb in c.SIZES:
        if sz[s].get("bytes") != nb:
            errs.append(f"B{b}/{s}: bytes {sz[s].get('bytes')} != {nb}")
            ok = False
        g = sz[s].get("gross_us", {})
        if sorted(g) != sorted(c.ARM_NAMES):
            errs.append(f"B{b}/{s}: arm inventory has {len(g)} arms (missing {sorted(set(c.ARM_NAMES) - set(g))[:3]}, extra {sorted(set(g) - set(c.ARM_NAMES))[:3]})")
            ok = False
            continue
        for n in c.ARM_NAMES:
            v = g[n]
            if not isinstance(v, list) or len(v) != c.REPS or not c.finite_pos(v):
                errs.append(f"B{b}/{s}/{n}: expected exactly {c.REPS} finite positive samples, got {len(v) if isinstance(v, list) else v!r}")
                ok = False
                break
    bn = d.get("baseline_null_node_us", {})
    for k, need in (("before", c.BASE_BEFORE), ("after", c.BASE_BEFORE)):
        v = bn.get(k)
        if not isinstance(v, list) or len(v) != need or not c.finite_pos(v):
            errs.append(f"B{b}: baseline {k} needs {need} finite positive samples")
            ok = False
    mids = bn.get("mid", {})
    if sorted(mids) != sorted(s for s, _ in c.SIZES) or any((not isinstance(v, list)) or len(v) != c.BASE_MID or not c.finite_pos(v) for v in mids.values()):
        errs.append(f"B{b}: mid baselines incomplete")
        ok = False
    if sorted(a["name"] for a in d.get("arms", [])) != sorted(c.ARM_NAMES):
        errs.append(f"B{b}: arm metadata inventory")
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("res")
    ap.add_argument("--sm", type=int, default=c.SM_TARGET)
    ap.add_argument("--mem", type=int, default=c.MEM_TARGET)
    a = ap.parse_args()
    res = Path(a.res)
    out, cells = analyze(res, a.sm, a.mem)
    xc.dump(res / "verdict.json", out)
    if cells:
        with open(res / "xp1v3_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0]))
            w.writeheader()
            w.writerows(cells)
    write_report(res, out, cells)
    extra = f" h1={out.get('h1_counts')} aa_max_dev={out.get('aa_max_dev')}" if "h1_counts" in out else " " + "; ".join(out["invalid"][:3])
    print(f"XP1V3 VERDICT {out['verdict']}{extra}", flush=True)
    sys.exit(3 if out["verdict"] == "INVALID" else 0)


def analyze(res: Path, sm: int, mem: int):
    errs: list = []
    # ---- identity / closure / receipts
    bp = jload(res / "build_pins.json", errs, "build")
    so_md5 = bp["build"]["so_md5"] if bp else None
    cl_pre, cl_post = jload(res / "closure_pre.json", errs, "closure"), jload(res / "closure_post.json", errs, "closure")
    for nm, cl in (("pre", cl_pre), ("post", cl_post)):
        if cl is not None and cl.get("ok") is not True:
            errs.append(f"closure_{nm}: {cl.get('why')}")
    if cl_pre and cl_post and cl_pre.get("manifest_md5") != cl_post.get("manifest_md5"):
        errs.append("closure manifest md5 changed during the attempt")
    procs = {t: jload(res / f"proc_{t}.json", errs, f"process {t}") for t in ("warm", "B1", "B2", "profile")}
    sass_md5s = set()
    for t, p in procs.items():
        if p is None:
            continue
        if so_md5 and p.get("so_md5_at_load") != so_md5:
            errs.append(f"process {t}: loaded .so md5 {p.get('so_md5_at_load')} != build {so_md5}")
        if not p.get("mapped_in_process"):
            errs.append(f"process {t}: .so not found in /proc/self/maps")
        em = p.get("emulation", {})
        if em.get("torch_vs_numpy") != "ok" or em.get("steps_checked") != 32:
            errs.append(f"process {t}: emulation receipt incomplete")
        sgj = jload(res / f"sass_gate_{t}.json", errs, f"sass gate {t}")
        if sgj is not None and (sgj.get("pass") is not True or sgj.get("errors") or sorted(r.get("arm") for r in sgj.get("rows", [])) != sorted(c.ARM_NAMES)):
            errs.append(f"sass_gate_{t}.json is not a clean pass over exactly the 90 fixed arm identities")
        nm = jload(res / f"numerics_{t}.json", errs, f"numerics {t}")
        if nm is not None:
            rows = nm.get("rows", [])
            sized = [r for r in rows if "size" in r]
            pats = [r for r in rows if "pattern" in r]
            want_pairs = sorted((s, n) for s, _ in c.SIZES for n in c.ARM_NAMES)
            if nm.get("errors") or sorted((r.get("size"), r.get("arm")) for r in sized) != want_pairs or not all(r.get("ok") is True for r in sized):
                errs.append(f"numerics_{t}.json: sized rows are not exactly the 540 distinct (size, arm) pairs, all ok")
            if sorted(r.get("pattern") for r in pats) != sorted(["random", "zeros", "ones", "alt80", "max7f"]) or \
                    not all(r.get("ok") is True and r.get("arms") == 90 for r in pats):
                errs.append(f"numerics_{t}.json: patterns are not exactly random/zeros/ones/alt80/max7f, 90 arms each, ok")
        fp = res / f"sass_full_{t}.txt"
        if not fp.exists():
            errs.append(f"sass_full_{t}.txt missing")
        else:
            import hashlib
            actual = hashlib.md5(fp.read_bytes()).hexdigest()
            if actual != p.get("sass_full_md5"):
                errs.append(f"sass_full_{t}.txt md5 {actual} != the process-reported digest {p.get('sass_full_md5')}")
            sass_md5s.add(actual)
            if c.twin_body_errors(fp.read_text()):
                errs.append(f"sass_full_{t}.txt: twin bodies differ")
    if len(sass_md5s) > 1:
        errs.append("full SASS differs between processes")
    # ---- profile contract first (mandatory)
    pc = jload(res / "profile_contract.json", errs, "profile contract")
    pcells = jload(res / "profile_cells.json", errs, "profile cells")
    if pc is not None and (pc.get("pass") is not True or pc.get("groups") != len(c.profile_schedule())):
        errs.append(f"profile trace contract failed: {pc.get('errors', [])[:3]}")
    # ---- timing blocks
    blocks, ok_blocks = {}, True
    for b in (1, 2):
        d = jload(res / f"raw_B{b}.json", errs, f"block {b}")
        if d is None:
            ok_blocks = False
            continue
        if so_md5 and d.get("so_md5") != so_md5:
            errs.append(f"B{b}: .so md5 differs from build")
        ok_blocks &= check_block(d, b, errs)
        blocks[b] = d
    if len(blocks) == 2 and [ (a["name"], a["regs"], a["occ"], a["grid"]) for a in sorted(blocks[1]["arms"], key=lambda x: x["name"])] != \
            [(a["name"], a["regs"], a["occ"], a["grid"]) for a in sorted(blocks[2]["arms"], key=lambda x: x["name"])]:
        errs.append("arm launch metadata differs between blocks")
    # ---- clocks: timing windows, and the profile process
    smi = {}
    for b in (1, 2):
        p = res / f"smi_B{b}.csv"
        if b in blocks and p.exists():
            w = blocks[b].get("window", {})
            if not isinstance(w.get("t0"), (int, float)):
                errs.append(f"B{b}: no timing window")
                continue
            errs += c.clock_window_errors(c.parse_smi(p), w["t0"], w["t1"], sm, mem, 10, f"clock B{b}")
        else:
            errs.append(f"smi_B{b}.csv missing")
    pr = procs.get("profile")
    if pr and (res / "smi_profile.csv").exists() and (res / "profile_executed.json").exists():
        pw = json.loads((res / "profile_executed.json").read_text())["window"]
        errs += c.clock_window_errors(c.parse_smi(res / "smi_profile.csv"), pr["t_process_start"], pw["t1"], sm, mem, 10, "clock profile (process lifetime, incl. numerics)")
    else:
        errs.append("profile clock evidence missing")
    out = {"invalid": errs, "n_cells": 0, "aa_max_dev": None, "so_md5": so_md5}
    if errs or not ok_blocks or len(blocks) != 2:
        out["verdict"] = "INVALID"
        return out, []
    # ---- arithmetic (all inputs verified finite, complete, exactly 100 samples)
    cells, floor_viol, drift = [], [], []
    for b, d in sorted(blocks.items()):
        bn = d["baseline_null_node_us"]
        mb, ma = statistics.median(bn["before"]), statistics.median(bn["after"])
        if abs(ma - mb) > c.BASE_DRIFT_ABS_US and abs(ma / mb - 1) > c.BASE_DRIFT_REL:     # sealed rule: > 10 % AND > 1 us
            drift.append(f"B{b}: null-node baseline drift {mb:.3f} -> {ma:.3f} us")
        for s, v in bn["mid"].items():
            if abs(statistics.median(v) / mb - 1) > c.BASE_DRIFT_REL and abs(statistics.median(v) - mb) > c.BASE_DRIFT_ABS_US:
                drift.append(f"B{b}/{s}: mid baseline {statistics.median(v):.3f} vs {mb:.3f} us")
        base = statistics.median(bn["before"] + bn["after"])
        for s, nb in c.SIZES:
            g = d["sizes"][s]["gross_us"]
            net = {n: [x - base for x in g[n]] for n in c.ARM_NAMES}
            if any(x <= 0 for n in c.ARM_NAMES for x in net[n]):
                out["invalid"].append(f"B{b}/{s}: net sample <= 0 after subtracting baseline {base:.3f} us")
                continue
            floor_us = nb / c.FLOOR_BPS * 1e6
            for arm in c.all_arms():
                n = x1.aname(*arm)
                u = arm[0]
                if statistics.median(net[n]) < floor_us:
                    floor_viol.append(f"B{b}/{s}/{n}: net median {statistics.median(net[n]):.2f} < nominal floor {floor_us:.2f} us")
                ctl = x1.aname(u, 0, 0, 0)
                rn = [x / y for x, y in zip(net[n], net[ctl])]
                rg = [x / y for x, y in zip(g[n], g[ctl])]
                if not (c.finite_pos(rn) and c.finite_pos(rg)):
                    out["invalid"].append(f"B{b}/{s}/{n}: non-finite ratio")
                    continue
                med, lo, hi = ci(rn)
                gm, glo, ghi = ci(rg)
                if not all(map(math.isfinite, (med, lo, hi, gm, glo, ghi))):
                    out["invalid"].append(f"B{b}/{s}/{n}: non-finite interval")
                    continue
                netcls = cls(lo, hi) if arm[1] > 0 else ("AA" if arm[3] else "CTL")
                if netcls == "EXPOSED" and glo <= c.GROSS_EXPOSED_FLOOR:
                    netcls = "AMBIG"          # exposure that vanishes without the baseline subtraction is not reported as exposure
                cells.append({"block": b, "size": s, "arm": n, "U": u, "N": arm[1], "MIX": arm[2], "twin": arm[3], "ratio_med": med,
                              "ci_lo": lo, "ci_hi": hi, "gross_ratio_med": gm, "gross_ci_lo": glo, "gross_ci_hi": ghi, "class": netcls,
                              "net_us_med": statistics.median(net[n]), "floor_us": floor_us, "regs": next(x["regs"] for x in d["arms"] if x["name"] == n),
                              "occ": next(x["occ"] for x in d["arms"] if x["name"] == n)})
    if drift:
        out["invalid"] += drift
    if floor_viol:
        out["invalid"].append("FLOOR VIOLATION: " + "; ".join(floor_viol[:3]))
    aa = [r for r in cells if r["twin"]]
    out["aa_max_dev"] = max(abs(r["ratio_med"] - 1) for r in aa)
    for r in aa:
        if abs(r["ratio_med"] - 1) > c.AA_TOL:
            out["invalid"].append(f"A/A B{r['block']}/{r['size']}/U{r['U']}: |median-1| = {abs(r['ratio_med'] - 1):.4f} > {c.AA_TOL}")
    # ---- profile: paired kernel-duration ratios and profile A/A (8 arms x 4 sizes x 12 reps, both arms profiled)
    pcl = pcells["cells"]
    prof = {}
    for s in c.H1_SIZES:
        for u in c.H1_U:
            ctl = pcl[f"{s}/{x1.aname(u, 0, 0, 0)}"]
            twin = pcl[f"{s}/{x1.aname(u, 0, 0, 1)}"]
            if len(ctl) != c.PROFILE_REPS or len(twin) != c.PROFILE_REPS or not c.finite_pos(ctl + twin):
                out["invalid"].append(f"profile {s}/U{u}: control/twin sample count")
                continue
            aa_p = statistics.median(t / q for t, q in zip(twin, ctl))
            if abs(aa_p - 1) > c.PROFILE_AA_TOL:
                out["invalid"].append(f"profile A/A {s}/U{u}: {aa_p:.4f}")
            for m in c.H1_MIX:
                arm = pcl[f"{s}/{x1.aname(u, c.H1_N, m, 0)}"]
                if len(arm) != c.PROFILE_REPS or not c.finite_pos(arm):
                    out["invalid"].append(f"profile {s}/U{u}/M{m}: sample count")
                    continue
                prof[(s, u, m)] = ci([x / y for x, y in zip(arm, ctl)])
    if out["invalid"]:
        out["verdict"] = "INVALID"
        out["n_cells"] = len(cells)
        return out, cells
    h1 = []
    for s in c.H1_SIZES:
        for u in c.H1_U:
            for m in c.H1_MIX:
                pb = [next(r for r in cells if r["block"] == b and r["size"] == s and r["U"] == u and r["MIX"] == m and r["N"] == c.H1_N
                           and not r["twin"]) for b in (1, 2)]
                cl = [r["class"] for r in pb]
                tag = "HIDDEN" if cl == ["HIDDEN", "HIDDEN"] else "EXPOSED" if cl == ["EXPOSED", "EXPOSED"] else "AMBIG"
                pm, plo, phi = prof[(s, u, m)]
                if (tag == "HIDDEN" and plo > c.HIDE_TH) or (tag == "EXPOSED" and phi <= c.HIDE_TH):
                    tag = "AMBIG"                       # the profiled kernel durations contradict the clean timing
                h1.append({"size": s, "U": u, "MIX": m, "class": tag, "blocks": cl, "ratio": [r["ratio_med"] for r in pb],
                           "ci": [[r["ci_lo"], r["ci_hi"]] for r in pb], "profile_ratio": pm, "profile_ci": [plo, phi]})
    out["h1"] = h1
    nh, ne = sum(x["class"] == "HIDDEN" for x in h1), sum(x["class"] == "EXPOSED" for x in h1)
    out["h1_counts"] = {"hidden": nh, "exposed": ne, "ambig": len(h1) - nh - ne, "cells": len(h1)}
    out["verdict"] = "ALU9_HIDDEN" if nh == len(h1) else "ALU9_EXPOSED" if ne >= 1 else "ALU9_MIXED"
    out["n_cells"] = len(cells)
    return out, cells


def write_report(res: Path, out, cells):
    L = [f"# XP1 v3 report (script-derived; AA_TOL={c.AA_TOL}, HIDE_TH={c.HIDE_TH}, profile AA {c.PROFILE_AA_TOL})", "", f"**VERDICT: {out['verdict']}**", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"]] + [""]
    if "h1" in out:
        L += ["## H1 cells (N = 9, MIX 0/1, U 4/8, sizes >= 28 MB): clean timing (net of the null-node baseline) per block + the profiled paired kernel-duration ratio", "",
              "| size | U | MIX | class | B1 ratio [CI] | B2 ratio [CI] | profile ratio [CI] |", "|---|---|---|---|---|---|---|"]
        for x in out["h1"]:
            L.append(f"| {x['size']} | {x['U']} | {x['MIX']} | {x['class']} | {x['ratio'][0]:.4f} [{x['ci'][0][0]:.4f}, {x['ci'][0][1]:.4f}] | "
                     f"{x['ratio'][1]:.4f} [{x['ci'][1][0]:.4f}, {x['ci'][1][1]:.4f}] | {x['profile_ratio']:.4f} [{x['profile_ci'][0]:.4f}, {x['profile_ci'][1]:.4f}] |")
        by = {}
        for r in cells:
            if r["N"] > 0 and not r["twin"]:
                by.setdefault((r["size"], r["U"], r["MIX"]), {}).setdefault(r["N"], []).append(r["class"])
        L += ["", "## Knee table (EXPLORATORY outside the 16 H1 cells; only H1 cells have a paired profile): largest nominal N hidden in both blocks", "",
              "| size | U | MIX | knee N |", "|---|---|---|---|"]
        for (s, u, m), d in sorted(by.items()):
            k = 0
            for n in sorted(d):
                if d[n] == ["HIDDEN", "HIDDEN"]:
                    k = n
                else:
                    break
            L.append(f"| {s} | {u} | {m} | {k} |")
        L += ["", "N is the source-level op count; quote SASS instructions per word from sass_gate_*.json. Occupancy/registers change with N inside each arm.",
              "Diagnostic only: a synthetic stream, no serving or real-kernel claim; the 4.8 TB/s floor is a nominal logical-byte model, not a measured HBM counter."]
    (res / "xp1v3_report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
