#!/usr/bin/env python3
"""K-16 -- cache-hint sweep on the weight stream of vjeux's bf16 GEMV kernels, inside one call.

Measurements only; the lab copy is never submitted and no existing file changes.

The published small-m path (`cgemv` for the 12-bit plane at m = 1, `sgemv` for the unpooler slice, `rgemv` for the
router) loads every weight byte with plain `__ldg` = `ld.global.nc`, which allocates in L1. The lab copy
(`vj_bf16_hint_lab.py`, Apache-2.0 copy of vjeux okc-2026 @3fa2f6b) templates those three kernels on a HINT and
switches at launch:

  0  `__ldg` (= published baseline)          1  `.L1::no_allocate`
  2  `.L1::no_allocate.L2::256B` (prefetch)  3  `.L1::evict_first`        4  `.L2::256B`

One build, one prepare, five hints, one graph per (shape, hint), timed interleaved so node drift cancels; hint 0 is
also captured twice and reported as `0b`, the A/A noise floor. Numerics are checked against the problem's own
reference for every hint and shape. Scope: the m <= 16 shapes (x is tiny there, which is the hypothesis). The m >= 8
tensor-core path feeds weights by `cp.async.bulk` (TMA), a different mechanism (`.L2::cache_hint` policy operand),
deliberately not touched here.

Legality: within-call load hints only. No L2 persistence between calls, no access-policy window, no cross-call
state, no precision change; the dequant, the reduction order and every store are the published ones.

usage (repo root, okc_dev):  python3 h200/spec/k-cachehint/hint_sweep.py --out h200/results/spec/k-cachehint
Local: sm_90a-only kernel -> compile-check only (h200/spec/k-ring/compile_sm90_lab.py).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "h200"))

LAB = Path(__file__).resolve().parent / "vj_bf16_hint_lab.py"
HINTS = [(0, "published __ldg"), (1, "L1::no_allocate"), (2, "L1::no_allocate + L2::256B"),
         (3, "L1::evict_first"), (4, "L2::256B (prefetch only)")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "h200/results/spec/k-cachehint"))
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--max-m", type=int, default=16)
    ap.add_argument("--budget-s", type=float, default=900.0)
    args = ap.parse_args(argv)

    import torch
    import replica_core as rc

    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prob = rc.Problem("bf16")
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    torch.cuda.synchronize()
    cases = prob.scored()
    pick = [i for i, c in enumerate(cases) if int(c.get("m", 0)) <= args.max_m]
    print(f"[k-cachehint] {prob.name} gpu={torch.cuda.get_device_name(0)} shapes(m<={args.max_m})={len(pick)}",
          flush=True)

    mod = rc.load_module(LAB, "k_cachehint_lab", rc.sandbox_dir("okc_spec_khint_"))
    t0 = time.time()
    state = mod.prepare(weights) if hasattr(mod, "prepare") else None
    torch.cuda.synchronize()
    prep_s = round(time.time() - t0, 1)
    print(f"[k-cachehint] prepare {prep_s}s", flush=True)

    timer = rc.Timer(flush_mb=256, gate_us=300.0, order="gate_flush", kind="read")
    ov = timer.overhead(30)["overhead_ns"]

    variants = HINTS + [(0, "published __ldg (A/A repeat)")]
    rows = []
    for n, i in enumerate(pick):
        if time.time() - t_start > args.budget_s:
            print("[k-cachehint] budget reached", flush=True)
            break
        case = cases[i]
        lab = rc.case_label(case)
        d0 = prob.make_input(case, rc.stable_seed(lab), weights)
        graphs = []
        for v, vname in variants:
            mod._HINT = v
            so = rc.clone_data(d0)
            g, out_o = rc.capture(lambda: mod.kernel_fn(so, state) if state is not None else mod.kernel_fn(so))
            g.replay()
            torch.cuda.synchronize()
            ok, msg = prob.check(d0, out_o, so, weights)
            graphs.append({"hint": v, "name": vname, "g": g, "so": so, "ok": bool(ok), "msg": str(msg)[:200]})
            if not ok:
                print(f"[k-cachehint] s{i} hint {v}: NUMERICS FAILED {msg}", flush=True)
        runs = {k: [] for k in range(len(graphs))}
        for rep_i in range(args.reps):
            # alternate the replay order: hint 0 (the baseline) and the A/A repeat are then measured equally often
            # first and last, so a warming clock or an allocator/DRAM state cannot favour a fixed position.
            order = range(len(graphs)) if rep_i % 2 == 0 else reversed(range(len(graphs)))
            for k in order:
                runs[k].append(timer.time_graph(graphs[k]["g"]))
        us = [(statistics.median(runs[k]) - ov) / 1e3 for k in range(len(graphs))]
        base = us[0]
        base_runs = runs[0]
        paired = [statistics.median([r / b for b, r in zip(base_runs, runs[k])]) for k in range(len(graphs))]
        row = {"index": i, "label": lab, "m": int(case.get("m", 0)), "base_us": round(base, 3),
               "variants": [{"hint": gr["hint"], "name": gr["name"], "us": round(u, 3),
                             "ratio": round(u / base, 4), "paired_ratio": round(pr, 4),
                             "check_ok": gr["ok"]}
                            for gr, u, pr in zip(graphs, us, paired)]}
        rows.append(row)
        cells = "  ".join(f"{gr['hint']}:{u:7.2f}({u / base:.4f}/{pr:.4f})" for gr, u, pr in zip(graphs, us, paired))
        print(f"  [{n + 1}/{len(pick)}] m={row['m']:<2d} {lab}: {cells}", flush=True)
        for gr in graphs:
            del gr["g"]
        del graphs
        torch.cuda.empty_cache()

    # The hint only touches the m = 1 GEMV kernels. m >= 8 shapes run the TMA/wgmma path, where every hint compiles
    # to the same code: they are reported separately as the "untouched" control, never pooled into the headline.
    def geo_of(mm_filter):
        out_ = {}
        for h, name in variants:
            rs = [v["paired_ratio"] for r in rows if mm_filter(r["m"])
                  for v in r["variants"] if v["hint"] == h and v["name"] == name]
            out_[f"{h}:{name}"] = round(math.exp(sum(math.log(x) for x in rs) / len(rs)), 4) if rs else None
        return out_

    geo = geo_of(lambda m: m == 1)
    geo_untouched = geo_of(lambda m: m > 1)
    doc = {"experiment": "k-cachehint", "what": "weight-load cache hints on vjeux bf16 m=1 GEMV kernels",
           "file": str(LAB.relative_to(REPO)), "file_sha256": rc.file_sha256(LAB),
           "gpu": {"name": torch.cuda.get_device_name(0), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                   "torch": torch.__version__},
           "prepare_s": prep_s, "reps": args.reps, "max_m": args.max_m,
           "timer": {"flush_mb": 256, "gate_us": 300.0, "order": "gate_flush", "overhead_ns": ov},
           "hints": [{"hint": h, "name": nm} for h, nm in HINTS],
           "geomean_ratio_m1": geo, "geomean_ratio_m_gt_1": geo_untouched, "shapes": rows,
           "total_s": round(time.time() - t_start, 1)}
    (out / "hint_sweep.json").write_text(json.dumps(doc, indent=1))
    (out / "hint_sweep.md").write_text(md(doc))
    print(f"[k-cachehint] wrote {out}/hint_sweep.json/.md in {doc['total_s']:.0f}s", flush=True)
    return 0


def md(doc: dict) -> str:
    g = doc["gpu"]
    L = ["# K-16 - weight-stream cache hints in vjeux's bf16 small-m GEMV kernels", "",
         f"{g['name']} ({g['sms']} SMs, torch {g['torch']}) · `{doc['file']}` sha256 "
         f"`{(doc['file_sha256'] or '')[:12]}` · prepare {doc['prepare_s']}s · {doc['reps']} interleaved replays · "
         "256 MB flush + 300 us gate · ratios vs hint 0 (published `__ldg`)", "",
         "`0b` is a second capture of hint 0: it is the A/A noise floor, so only a hint clearly outside the "
         "0/0b spread is real.", "",
         "## Geomean paired ratio over the m = 1 shapes (the only shapes the hint touches)", "",
         "| hint | what | geomean ratio |", "|---|---|---|"]
    for k, v in doc["geomean_ratio_m1"].items():
        h, name = k.split(":", 1)
        L.append(f"| {h} | {name} | {v} |")
    L.append("")
    if any(v is not None for v in doc["geomean_ratio_m_gt_1"].values()):
        L.append("## Geomean paired ratio over the m > 1 shapes (same binary, TMA/wgmma path: `_HINT` is ignored)")
        L.append("")
        L.append("| hint | what | geomean ratio |")
        L.append("|---|---|---|")
        for k, v in doc["geomean_ratio_m_gt_1"].items():
            h, name = k.split(":", 1)
            L.append(f"| {h} | {name} | {v} |")
        L.append("")
    L.append("## Per shape")
    L.append("")
    L.append("| # | m | shape | base us | " + " | ".join(f"h{x['hint']}" for x in doc["hints"])
             + " | 0b (A/A) | checks |")
    L.append("|" + "---|" * (4 + len(doc["hints"]) + 2))
    for r in doc["shapes"]:
        cells = " | ".join(f"{v['us']:.2f} ({v['ratio']:.4f} / {v['paired_ratio']:.4f})" for v in r["variants"])
        allok = all(v["check_ok"] for v in r["variants"])
        L.append(f"| {r['index']} | {r['m']} | {r['label']} | {r['base_us']:.2f} | {cells} | "
                 f"{'ok' if allok else '**FAILED**'} |")
    L.append("")
    L.append("Reading: a hint is actionable only if its ratio is below the 0b/0 spread on every m = 1 shape and the "
             "effect survives a judge check (bf16 threshold 1%). Above the spread → close cache-hint tuning on the "
             "weight stream (B19 / M-EVF were already negative for x-side hints). Ratios are paired per rep with the "
             "replay order alternating, and `0b` is a second capture of hint 0, so the 0/0b spread is the noise "
             "floor. The m > 1 rows must sit at 1.0000: if they do not, the run itself is noisy.")
    L.append("")
    L.append(f"Total {doc['total_s']:.0f}s.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
