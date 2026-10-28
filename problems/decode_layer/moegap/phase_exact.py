#!/usr/bin/env python3
"""Per-CTA WGS phases and stage counts on exact decode routing (lab only)."""
import argparse
import json
import os
import statistics
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LAYER = os.path.join(REPO, "problems", "decode_layer")
sys.path.insert(0, LAYER)
sys.path.insert(0, HERE)
import reference  # noqa: E402
from matched_lab import capture, load  # noqa: E402
from screen_variants import prepare_moe  # noqa: E402

DEBUG = os.path.join(LAYER, "rebase", "lab", "v_moedbg.py")
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]


def stage_packs(ids, grid):
    local = ids[(ids >= 0) & (ids < 32)].long().cpu()
    counts = torch.bincount(local, minlength=32).tolist()
    jobs = []
    for count in counts:
        if count > 8:
            jobs.extend(min(64, count - start) for start in range(0, count, 64))
        elif count:
            jobs.append(count)
    prefixes = []
    for costs, shift in ((CA, 9), (CB, 8)):
        pre = [0]
        for count in jobs:
            cost = costs[(count + 7) // 8 - 1]
            pre.append(pre[-1] + (cost << shift))
        prefixes.append((pre, costs, shift))
    packs = [{"packA": 0, "packB": 0} for _ in range(grid)]
    for pb, (pre, costs, shift) in enumerate(prefixes):
        nj = len(jobs)
        for cta in range(grid):
            if not nj:
                continue
            bounds = []
            for c in (cta, cta + 1):
                x = pre[-1] * c // grid
                lo, hi = 0, nj
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if pre[mid] <= x:
                        lo = mid
                    else:
                        hi = mid
                cost = costs[(jobs[lo] + 7) // 8 - 1]
                bounds.append((lo << shift) + (x - pre[lo]) // cost)
            if cta == grid - 1:
                bounds[1] = nj << shift
            for gs in range(bounds[0], bounds[1]):
                count = jobs[gs >> shift]
                nt = (count + 7) // 8
                key = "packA" if pb == 0 else "packB"
                packs[cta][key] += 1 << (8 * (nt - 1))
    return packs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=DEBUG)
    ap.add_argument("--indices", default="4,5,8,9,10,11")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "phase_exact.json"))
    args = ap.parse_args()
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    mod = load(args.candidate, "moegap_phase")
    st = prepare_moe(mod, weights)
    if len(st["ma_scratch"]) < 4:
        raise RuntimeError("candidate has no MoE debug scratch")
    dbg = st["ma_scratch"][3]
    G = st["nsm"]
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    records, summary = [], []
    for i in [int(v) for v in args.indices.split(",")]:
        exact = torch.load(os.path.join(HERE, "results", f"exact_{i}.pt"), map_location="cuda")
        T = exact["x"].shape[0]
        ext = mod._moe(T)
        ext.okc_set_pdl(0)
        ext.okc_set_coop(1)

        def fn():
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
            ext.okc_run(st["ma_w"], st["ma_scratch"], exact["x"], exact["ids"], exact["tw"], out, 0, 32, G)
            return out

        graph, out = capture(fn)
        packs = stage_packs(exact["ids"], G)
        shape_reps = []
        for rep in range(args.reps):
            dbg.zero_()
            torch.sum(flush, dim=0, out=sink)
            graph.replay()
            torch.cuda.synchronize()
            a = dbg[:G * 8].cpu().numpy()
            valid = a[::8] > 0
            t0 = a[::8][valid].min()
            for cta in range(G):
                if not valid[cta]:
                    continue
                rec = {"i": i, "T": T, "rep": rep, "cta": cta,
                       "route_us": float(a[cta * 8 + 1] - a[cta * 8]) / 1000.0,
                       "A_us": float(a[cta * 8 + 2] - a[cta * 8 + 1]) / 1000.0,
                       "B_us": float(a[cta * 8 + 3] - a[cta * 8 + 2]) / 1000.0,
                       "barrier_us": float(a[cta * 8 + 4] - a[cta * 8 + 3]) / 1000.0,
                       "final_us": float(a[cta * 8 + 5] - a[cta * 8 + 4]) / 1000.0,
                       "A_done_us": float(a[cta * 8 + 2] - t0) / 1000.0,
                       "B_done_us": float(a[cta * 8 + 3] - t0) / 1000.0,
                       "packA": packs[cta]["packA"], "packB": packs[cta]["packB"]}
                records.append(rec)
                shape_reps.append(rec)
        row = {"i": i, "T": T}
        for key in ("A_done_us", "B_done_us", "route_us", "A_us", "B_us", "barrier_us", "final_us"):
            vals = [r[key] for r in shape_reps]
            row[key] = {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}
        summary.append(row)
        print(f"PHASE_SHAPE {i} T={T} A_spread={row['A_done_us']['max'] - row['A_done_us']['min']:.3f} "
              f"B_spread={row['B_done_us']['max'] - row['B_done_us']['min']:.3f} "
              f"final={row['final_us']['median']:.3f}/{row['final_us']['max']:.3f}", flush=True)
        del graph, out, exact
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"records": records, "summary": summary}, open(args.out, "w"), indent=1)

    def counts(packed):
        return [(packed >> (8 * k)) & 255 for k in range(8)]

    for phase in ("A", "B"):
        for i in [int(v) for v in args.indices.split(",")] + [-1]:
            rows = [r for r in records if i < 0 or r["i"] == i]
            X = np.array([[1.0] + counts(r[f"pack{phase}"]) for r in rows])
            y = np.array([r[f"{phase}_us"] for r in rows])
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            residual = y - X @ coef
            print(f"PHASE_FIT {phase} i={i} coef={coef.tolist()} rmse={float(np.sqrt(np.mean(residual**2))):.4f} "
                  f"resid_max={float(residual.max()):.4f}", flush=True)
    print("PHASE_EXACT_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
