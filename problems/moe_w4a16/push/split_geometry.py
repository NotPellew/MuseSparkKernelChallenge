#!/usr/bin/env python3
import json
import math
import pathlib
import statistics
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]
G = 132


def ranges(jobs, pb):
    costs, shift = (CB, 8) if pb else (CA, 9)
    pre = [0]
    for count in jobs:
        pre.append(pre[-1] + (costs[(count + 7) // 8 - 1] << shift))
    out = []
    for cta in range(G):
        bounds = []
        for c in (cta, cta + 1):
            x = pre[-1] * c // G
            lo, hi = 0, len(jobs)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if pre[mid] <= x:
                    lo = mid
                else:
                    hi = mid
            cost = costs[(jobs[lo] + 7) // 8 - 1]
            bounds.append((lo << shift) + (x - pre[lo]) // cost)
        if cta == G - 1:
            bounds[1] = len(jobs) << shift
        out.append(tuple(bounds))
    return out


def packs(jobs, pb):
    key = "packB" if pb else "packA"
    shift = 8 if pb else 9
    out = []
    for g0, g1 in ranges(jobs, pb):
        packed = 0
        for gs in range(g0, g1):
            nt = (jobs[gs >> shift] + 7) // 8
            packed += 1 << (8 * (nt - 1))
        out.append({key: packed})
    return out


def geometry(jobs):
    out = []
    for g0, g1 in ranges(jobs, 0):
        separate = (g0 >> 4) != ((g1 - 1) >> 4)
        lead = min(16 - (g0 & 15), g1 - g0) if separate and (g0 & 15) else 0
        trail = g1 & 15 if separate and (g1 & 15) else 0
        out.append({"g0": g0, "g1": g1, "lead": lead, "trail": trail,
                    "slow": 7 <= lead <= 13 and trail >= 9})
    return out


def sd(values):
    return float(np.std(np.asarray(values, dtype=np.float64)))


def corr(a, b):
    if sd(a) == 0 or sd(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def binary_stats(y, slow):
    y = np.asarray(y, dtype=np.float64)
    slow = np.asarray(slow, dtype=bool)
    total = float(np.sum((y - y.mean()) ** 2))
    within = 0.0
    groups = {}
    for flag in (False, True):
        vals = y[slow == flag]
        within += float(np.sum((vals - vals.mean()) ** 2))
        groups[str(bool(flag))] = {"n": int(len(vals)), "mean_us": float(vals.mean()), "sd_us": sd(vals)}
    return {"r2": 1.0 - within / total if total else None, "groups": groups}


def analyze(label, rows, jobs):
    geom = geometry(jobs)
    expected = [p["packA"] for p in packs(jobs, 0)] + [p["packB"] for p in packs(jobs, 1)]
    measured = [r["packA"] for r in rows[:G]] + [r["packB"] for r in rows[:G]]
    if expected != measured:
        bad = next(i for i, (a, b) in enumerate(zip(expected, measured)) if a != b)
        raise AssertionError(f"{label}: stage-pack mismatch at {bad}: {expected[bad]} != {measured[bad]}")
    ctas = sorted({r["cta"] for r in rows})
    reps = sorted({r["rep"] for r in rows})
    by_cta = {c: [r for r in rows if r["cta"] == c] for c in ctas}
    means = {key: np.array([statistics.mean(r.get(key, r["A_us"]) for r in by_cta[c]) for c in ctas]) for key in ("A_us", "A_done_us")}
    slow = np.array([geom[c]["slow"] for c in ctas])
    a_class = binary_stats(means["A_us"], slow)
    done_class = binary_stats(means["A_done_us"], slow)
    x = np.array([[1.0, geom[c]["lead"], geom[c]["trail"], float(geom[c]["slow"])] for c in ctas])
    y = means["A_us"]
    pred = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    linear_r2 = 1.0 - float(np.sum((y - pred) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    class_means = {flag: float(y[slow == flag].mean()) for flag in (False, True)}
    residual = np.array([[r["A_us"] - class_means[slow[r["cta"]]] for r in sorted(by_cta[c], key=lambda r: r["rep"])]
                         for c in ctas]).T
    cta_residual = residual.mean(axis=0)
    replay_residual = residual - cta_residual[None, :]
    rep_corr = [corr(residual[a], residual[b]) for ai, a in enumerate(reps) for b in reps[ai + 1:]]
    rep_corr = [v for v in rep_corr if v is not None]
    return {
        "label": label,
        "jobs": jobs,
        "pack_verified_ctas": len(rows[:G]),
        "reps": len(reps),
        "A_mean_sd_us": sd(y),
        "slow_rule_A": a_class,
        "slow_rule_A_done_r2": done_class["r2"],
        "lead_trail_slow_linear_r2": linear_r2,
        "residual_after_slow_rule": {
            "systematic_cta_sd_us": sd(cta_residual),
            "replay_sd_us": sd(replay_residual),
            "median_rep_pair_corr": float(statistics.median(rep_corr)) if rep_corr else None,
            "rep_pair_corr": rep_corr,
        },
    }


def standalone_jobs(bs):
    if bs == 32:
        nts = [1] * 14
    elif bs == 128:
        nts = [2, 7] + [1] * 21
    elif bs == 256:
        nts = [5, 2, 3, 2, 2, 3, 2, 2, 2, 2, 3, 2, 4, 2, 3] + [1] * 13
    else:
        raise ValueError(bs)
    return [8 * (nt - 1) + 1 for nt in nts]


def decode_jobs(path):
    exact = torch.load(path, map_location="cpu", weights_only=False)
    ids = exact["ids"].cpu()
    local = ids[(ids >= 0) & (ids < 32)].long()
    counts = torch.bincount(local, minlength=32).tolist()
    jobs = []
    for count in counts:
        if count > 8:
            jobs.extend(min(64, count - start) for start in range(0, count, 64))
        elif count:
            jobs.append(count)
    return jobs


def main():
    out = []
    standalone = json.loads((ROOT / "problems/moe_w4a16/constant/results/wgs_fit_records.json").read_text())
    for bs in (32, 128, 256):
        rows = [r for r in standalone if r["bs"] == bs]
        out.append(analyze(f"Kimi standalone 0353 bs{bs}", rows, standalone_jobs(bs)))
    decode_dir = ROOT / "problems/decode_layer/moegap/results"
    for filename, source in (("phase_exact.json", "Opus decode 0415"), ("dyntail_phase.json", "Kimi dynamic 0482 control")):
        payload = json.loads((decode_dir / filename).read_text())
        for i in sorted({r["i"] for r in payload["records"]}):
            rows = [r for r in payload["records"] if r["i"] == i]
            out.append(analyze(f"{source} i{i} T{rows[0]['T']}", rows, decode_jobs(decode_dir / f"exact_{i}.pt")))
    dest = HERE / "results/split_geometry.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for r in out:
        slow = r["slow_rule_A"]
        fast_group = slow["groups"]["False"]
        slow_group = slow["groups"]["True"]
        residual = r["residual_after_slow_rule"]
        print(f"GEOM {r['label']} jobs={len(r['jobs'])} sd={r['A_mean_sd_us']:.3f}us "
              f"slow={slow_group['n']} fast={fast_group['n']} "
              f"means={slow_group['mean_us']:.3f}/{fast_group['mean_us']:.3f}us "
              f"within_sd={slow_group['sd_us']:.3f}/{fast_group['sd_us']:.3f}us "
              f"R2_A={100 * slow['r2']:.1f}% R2_Adone={100 * r['slow_rule_A_done_r2']:.1f}% "
              f"R2_linear={100 * r['lead_trail_slow_linear_r2']:.1f}% "
              f"resid_sys/replay={residual['systematic_cta_sd_us']:.3f}/{residual['replay_sd_us']:.3f}us "
              f"rep_corr={residual['median_rep_pair_corr']:.3f}", flush=True)
    print(f"GEOM_WROTE {dest}", flush=True)


if __name__ == "__main__":
    main()
