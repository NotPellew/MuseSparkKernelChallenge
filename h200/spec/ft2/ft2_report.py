#!/usr/bin/env python3
"""FT-2 table builder: P1 (clean CUDA-graph timing, A/A) + P2 (nsys node trace) + P4 (nvidia-smi) -> one CSV per problem.

  python3 ft2_report.py --problem bf16|prefill --dir h200/results/ft2/<problem> [--out TABLE.csv]
Inputs in --dir (written by ft2.sh): time_A.jsonl, time_B.jsonl, kernels_n.csv, gaps_n.csv, shapes_n.csv,
nsys_n.schedule.json, smi_*.csv (optional).

Columns = FT-1's (h200/spec/ft1/ft1_report.py COLS) so the tables concatenate; kinds used: total / busy / PDL-wait / gap / role.
  total row  clean_us = P1 p50 of process A MINUS the replay overhead (as FT-1; raw p50 and p10/p90 in `evidence`), nsys_us = nsys
             span (first kernel start .. last end), floor = judge SOL (TASK floor == reference formula, G1), excess = clean - floor,
             score_pct_per_us / pct_if_removed = 100 x weight / (n_loads x L_load) per us of this shape (L_load = sum weight x clean)
  busy row   one per graph node: nsys_us = exclusive time by rule A (overlap credited to the predecessor), nsys_ruleB_us = rule B;
             floor only on the MAIN kernel of a bf16 shape (the single GEMM the formula describes); clean_us "not measured"
  PDL-wait   the part of a node that runs while an earlier-started node still runs
  role row   (prefill) kernels grouped attention / experts / dense_gemm / glue (ftlib.prefill_group); nsys_us = sum of rule A,
             floor = component floor from the reference formula
  gap row    nothing running between two kernels of one replay
Gates (written to checks.txt; a failed gate labels rows, it never edits numbers):
  G1 floor: TASK floor vs reference.speed_of_light_ns within 1 %
  G2 nsys : |nsys span - P1 clean (p50 - overhead)| / clean <= 3 %  else the shape's rows carry note "split distorted"
  G3 A/A  : |p50_A - p50_B| / p50_A reported per shape; median and max printed (noise floor of this run)
  G4 stable kernel list: replays whose kernel list differs from the modal one (n_odd) must be <= 10 %
  G5 route: bf16 route table identical between process A and B (else the prepare-time lab chose differently)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ft_phase"))
import ftlib  # noqa: E402


def load_jsonl(p: Path) -> dict:
    out = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[r["index"]] = r
    return out


def load_csv(p: Path) -> list[dict]:
    return ftlib.read_rows(p) if p.exists() else []


def short(name: str, w: int = 90) -> str:
    import re
    return re.sub(r"\s+", " ", re.sub(r"\(.*$", "", name))[:w]


NM = "not measured"


def board_label(problem: str) -> str:
    try:
        b = json.loads((HERE.parents[1] / "BOARD.json").read_text())[problem]
        return f"{b['label']} {b.get('md5') or b['sha256'][:8]}"
    except Exception:  # noqa: BLE001
        return problem


def build(d: Path, problem: str) -> tuple[list[dict], list[str], list[dict]]:
    A = load_jsonl(d / "time_A.jsonl")
    B = load_jsonl(d / "time_B.jsonl")
    shapes = {int(r["shape_idx"]): r for r in load_csv(d / "shapes_n.csv")}
    kern = load_csv(d / "kernels_n.csv")
    gaps = load_csv(d / "gaps_n.csv")
    sched = json.loads((d / "nsys_n.schedule.json").read_text()) if (d / "nsys_n.schedule.json").exists() else {"shapes": [], "overhead": {}}
    meta_a = json.loads((d / "meta_time_A.json").read_text()) if (d / "meta_time_A.json").exists() else {}
    meta_b = json.loads((d / "meta_time_B.json").read_text()) if (d / "meta_time_B.json").exists() else {}
    sinfo = {s["index"]: s for s in sched["shapes"]}
    fname = board_label(problem)
    idxs = sorted(set(A) | set(shapes))
    # clean totals first: the score weights need every shape of a load (clean = P1 p50 minus the replay overhead, as FT-1)
    clean = {}
    for i in idxs:
        a = A.get(i)
        if a:
            ov = (a.get("overhead_ns") or 4060.0) / 1e3
            clean[i] = a["p50_us"] - ov
    loads: dict[str, float] = {}
    for i, a in A.items():
        if i in clean:
            loads[a.get("load") or a["label"]] = loads.get(a.get("load") or a["label"], 0.0) + (a.get("weight") or 1) * clean[i]
    rows, checks, aa = [], [], []
    for i in idxs:
        a = A.get(i)
        b = B.get(i)
        sh = shapes.get(i)
        label = (a or {}).get("label") or (sh or {}).get("shape") or str(i)
        weight = (a or {}).get("weight") or (sh or {}).get("weight") or 1
        floor = (a or {}).get("task_floor_us")
        ref_floor = (a or {}).get("ref_floor_us")
        note = []
        if floor is not None and ref_floor not in (None, 0):
            dev = abs(floor - ref_floor) / ref_floor
            if dev > 0.01 + 0.06 / ref_floor:       # TASK.md prints one decimal
                checks.append(f"G1 FAIL shape {i}: TASK floor {floor:.1f} vs reference formula {ref_floor:.1f} ({100 * dev:.1f} %)")
                note.append("floor mismatch (hidden routing fields?)")
        span = float(sh["span_us"]) if sh and sh.get("span_us") not in (None, "") else None
        cl = clean.get(i)
        if cl and span:
            dev = abs(span - cl) / cl
            if dev > 0.03:
                note.append(f"split distorted ({100 * dev:.1f} % nsys span vs P1 clean)")
                checks.append(f"G2 FAIL shape {i}: nsys span {span:.2f} vs P1 clean {cl:.2f} us ({100 * dev:.1f} %)")
        if sh and int(sh.get("n", 0) or 0) and int(sh.get("n_odd", 0) or 0) > 0.1 * (int(sh["n"]) + int(sh["n_odd"])):
            checks.append(f"G4 FAIL shape {i}: {sh['n_odd']} of {int(sh['n']) + int(sh['n_odd'])} replays had another kernel list")
        delta = None
        if a and b:
            delta = 100 * abs(a["p50_us"] - b["p50_us"]) / a["p50_us"]
            aa.append({"index": i, "shape": label, "p50_A": a["p50_us"], "p50_B": b["p50_us"], "delta_pct": delta})
        L = loads.get((a or {}).get("load") or label)
        spu = None if not (L and len(loads)) else 100.0 * weight / (len(loads) * L)
        base = {"problem": problem, "file": fname, "shape": label, "idx": i}
        excess = None if cl is None or floor is None else cl - floor
        ev = ""
        if a:
            ev = (f"P1 A p50 {a['p50_us']:.2f} (p10 {a['p10_us']:.2f} p90 {a['p90_us']:.2f}, n {a['n']}), replay overhead "
                  f"{(a.get('overhead_ns') or 4060.0) / 1e3:.2f} us" + ("" if a.get('overhead_ns') else " (measured value unusable: the 4.06 us judge median is used)") + (f"; A/A |B-A| {delta:.2f} %" if delta is not None else "")
                  + (f"; route {a['route']}" if a.get("route") else ""))
        rows.append({**base, "item": "TOTAL graph replay", "role": "total", "kind": "total", "clean_us": ftlib.fnum(cl),
                     "nsys_us": ftlib.fnum(span), "nsys_ruleB_us": ftlib.fnum(span), "floor_sol_us": ftlib.fnum(floor),
                     "floor_actual_us": NM, "excess_us": ftlib.fnum(excess), "excess_basis": "P1 clean - judge SOL",
                     "sglang_us": NM, "score_pct_per_us": ftlib.fnum(spu, 4),
                     "pct_if_removed": ftlib.fnum(None if (excess is None or spu is None) else excess * spu, 3), "time_shift_us": NM,
                     "why_hypothesis": NM, "falsifier_test": NM, "mechanism": NM, "evidence": "; ".join(filter(None, [ev] + note))})
        ks = [k for k in kern if int(k["shape_idx"]) == i]
        main = max(ks, key=lambda k: float(k["dur_us"] or 0)) if ks else None
        comp = (sinfo.get(i) or {}).get("component_floor_us") or (a or {}).get("component_floor_us")
        gsum: dict[str, float] = {}
        for k in ks:
            ismain = problem == "bf16" and main is k
            grp = ftlib.prefill_group(k["kernel"]) if problem == "prefill" else ("gemm" if ismain else "aux")
            fl = floor if ismain else None
            ex = float(k["excl_us"] or 0)
            kbase = {**base, "item": f"[{k['ordinal']}] {short(k['kernel'])}", "role": grp, "sglang_us": NM, "floor_actual_us": NM,
                     "time_shift_us": NM, "why_hypothesis": NM, "falsifier_test": NM, "mechanism": NM}
            spk = spu
            rows.append({**kbase, "kind": "busy", "clean_us": NM, "nsys_us": k["excl_us"], "nsys_ruleB_us": k.get("exclb_us", ""),
                         "floor_sol_us": ftlib.fnum(fl), "excess_us": ftlib.fnum(None if fl is None else ex - fl),
                         "excess_basis": "nsys rule A - judge SOL (the one GEMM)" if fl is not None else "no per-kernel floor",
                         "score_pct_per_us": ftlib.fnum(spk, 4), "pct_if_removed": ftlib.fnum(None if (fl is None or spk is None) else (ex - fl) * spk, 3),
                         "evidence": f"P2 node trace: own dur {k['dur_us']} (p10 {k['dur_p10']} p90 {k['dur_p90']}), exclusive A {k['excl_us']}, "
                                     f"start +{k['start_us']} us" + ("; main kernel" if ismain else "")})
            if float(k["overlap_us"] or 0) > 0.05:
                rows.append({**kbase, "kind": "PDL-wait", "clean_us": NM, "nsys_us": k["overlap_us"], "nsys_ruleB_us": NM, "floor_sol_us": "",
                             "excess_us": "", "excess_basis": "", "score_pct_per_us": "", "pct_if_removed": "",
                             "evidence": "time this kernel runs while an earlier-started kernel is still running (credited to that predecessor by rule A)"})
            if problem == "prefill":
                gsum[grp] = gsum.get(grp, 0.0) + ex
        if problem == "prefill" and comp:
            for g, tot in sorted(gsum.items()):
                fl = comp.get(g)
                rows.append({**base, "item": f"group {g}", "role": g, "kind": "role", "clean_us": NM, "nsys_us": ftlib.fnum(tot),
                             "nsys_ruleB_us": NM, "floor_sol_us": ftlib.fnum(fl), "floor_actual_us": NM,
                             "excess_us": ftlib.fnum(None if fl is None else tot - fl), "excess_basis": "nsys rule A sum - component floor",
                             "sglang_us": NM, "score_pct_per_us": ftlib.fnum(spu, 4),
                             "pct_if_removed": ftlib.fnum(None if (fl is None or spu is None) else (tot - fl) * spu, 3), "time_shift_us": NM,
                             "why_hypothesis": NM, "falsifier_test": NM, "mechanism": NM,
                             "evidence": "component floor = max(bytes/4.8TB/s, FLOP/989T) of this group's terms of reference.speed_of_light_ns; the group floors add up to >= the judge floor (max of sums <= sum of maxes)"})
        for g in [g for g in gaps if int(g["shape_idx"]) == i]:
            gus = g["gap_us"]
            rows.append({**base, "item": f"gap [{g['before_ordinal']}] -> [{g['after_ordinal']}]", "role": "gap", "kind": "gap", "clean_us": NM,
                         "nsys_us": gus, "nsys_ruleB_us": gus, "floor_sol_us": "", "floor_actual_us": NM, "excess_us": gus,
                         "excess_basis": "idle time between two kernels of one replay", "sglang_us": NM,
                         "score_pct_per_us": ftlib.fnum(spu, 4), "pct_if_removed": ftlib.fnum(None if spu is None else float(gus) * spu, 3),
                         "time_shift_us": NM, "why_hypothesis": NM, "falsifier_test": NM, "mechanism": NM,
                         "evidence": f"P2 node trace, present in {g['n_present']} replays"})
    # G3 / G5
    if aa:
        ds = sorted(x["delta_pct"] for x in aa)
        checks.append(f"G3 A/A |p50_A - p50_B|: median {ds[len(ds) // 2]:.2f} %  max {ds[-1]:.2f} % over {len(ds)} shapes; shapes > 1 %: "
                      + (", ".join(str(x['index']) for x in aa if x['delta_pct'] > 1.0) or "none"))
    ra, rb = meta_a.get("route_table"), meta_b.get("route_table")
    if ra and rb:
        diff = [k for k in ra if ra.get(k) != rb.get(k)]
        checks.append("G5 route table A vs B: " + ("identical" if not diff else f"DIFFERENT at {diff[:10]}"))
    return rows, checks, aa


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    rows, checks, aa = build(d, a.problem)
    out = Path(a.out) if a.out else d / f"ft2_{a.problem}_table.csv"
    ftlib.write_rows(out, rows)
    with open(d / "aa.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["index", "shape", "p50_A", "p50_B", "delta_pct"])
        w.writeheader()
        w.writerows(aa)
    smis = sorted(d.glob("smi_*.csv"))
    for s in smis:
        info = ftlib.smi_summary(s)
        checks.append(f"P4 {s.name}: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items()))
    (d / "checks.txt").write_text("\n".join(checks) + "\n")
    print("\n".join(checks))
    print(f"FT2_REPORT OK: {out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
