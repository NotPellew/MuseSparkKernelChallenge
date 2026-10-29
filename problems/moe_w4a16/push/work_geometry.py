#!/usr/bin/env python3
import json
import pathlib
import statistics

import numpy as np
import torch

import split_geometry as sg

ROOT = sg.ROOT
HERE = sg.HERE
G = sg.G


def fit(y, x):
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0 or np.std(x) == 0:
        return None
    design = np.column_stack([np.ones(len(y)), x])
    pred = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return 1.0 - float(np.sum((y - pred) ** 2)) / total


def metadata(jobs, experts=None, nonfirst=None):
    if experts is None:
        experts = list(range(len(jobs)))
    if nonfirst is None:
        nonfirst = [False] * len(jobs)
    geom = sg.geometry(jobs)
    features = {name: [] for name in (
        "nonfirst_chunk_stages", "job_switches", "expert_switches", "token_stage_sum",
        "finisher_proxy", "lead_stages", "trail_stages")}
    for cta, (g0, g1) in enumerate(sg.ranges(jobs, 0)):
        sequence = [gs >> 9 for gs in range(g0, g1)]
        features["nonfirst_chunk_stages"].append(sum(nonfirst[j] for j in sequence))
        features["job_switches"].append(sum(a != b for a, b in zip(sequence, sequence[1:])))
        expert_sequence = [experts[j] for j in sequence]
        features["expert_switches"].append(sum(a != b for a, b in zip(expert_sequence, expert_sequence[1:])))
        features["token_stage_sum"].append(sum(jobs[j] for j in sequence))
        features["finisher_proxy"].append(int(geom[cta]["lead"] > 0))
        features["lead_stages"].append(geom[cta]["lead"])
        features["trail_stages"].append(geom[cta]["trail"])
    return geom, features


def analyze(label, rows, jobs, experts=None, nonfirst=None):
    ctas = list(range(G))
    by_cta = {c: [r for r in rows if r["cta"] == c] for c in ctas}
    y = np.array([statistics.mean(r["A_us"] for r in by_cta[c]) for c in ctas])
    geom, features = metadata(jobs, experts, nonfirst)
    slow = np.array([g["slow"] for g in geom])
    class_means = {flag: y[slow == flag].mean() for flag in (False, True)}
    residual = y - np.array([class_means[flag] for flag in slow])
    per_feature = {name: fit(residual, values) for name, values in features.items()}
    variable = [name for name, values in features.items() if np.std(values) > 0]
    x = np.column_stack([np.ones(G)] + [features[name] for name in variable])
    pred = x @ np.linalg.lstsq(x, residual, rcond=None)[0]
    total_ss = float(np.sum((residual - residual.mean()) ** 2))
    r2 = 1.0 - float(np.sum((residual - pred) ** 2)) / total_ss
    adjusted = 1.0 - (1.0 - r2) * (G - 1) / (G - len(variable) - 1)
    return {
        "label": label,
        "baseline": "per-CTA mean A_us residual after the 7-13 lead / >=9 trail class",
        "residual_sd_us": float(np.std(residual)),
        "r2_per_feature": per_feature,
        "r2_total": r2,
        "r2_total_adjusted": adjusted,
        "total_features": variable,
        "nonfirst_jobs": [j for j, flag in enumerate(nonfirst or []) if flag],
        "feature_values": features,
    }


def decode_metadata(path):
    exact = torch.load(path, map_location="cpu", weights_only=False)
    ids = exact["ids"].cpu()
    local = ids[(ids >= 0) & (ids < 32)].long()
    counts = torch.bincount(local, minlength=32).tolist()
    jobs, experts, nonfirst = [], [], []
    for expert, count in enumerate(counts):
        if count > 8:
            for start in range(0, count, 64):
                jobs.append(min(64, count - start))
                experts.append(expert)
                nonfirst.append(start > 0)
        elif count:
            jobs.append(count)
            experts.append(expert)
            nonfirst.append(False)
    return jobs, experts, nonfirst


def main():
    out = []
    standalone = json.loads((ROOT / "problems/moe_w4a16/constant/results/wgs_fit_records.json").read_text())
    for bs in (128, 256):
        rows = [r for r in standalone if r["bs"] == bs]
        out.append(analyze(f"Kimi standalone 0353 bs{bs}", rows, sg.standalone_jobs(bs)))
    decode_dir = ROOT / "problems/decode_layer/moegap/results"
    payload = json.loads((decode_dir / "phase_exact.json").read_text())
    for i in (8, 9, 10, 11):
        rows = [r for r in payload["records"] if r["i"] == i]
        jobs, experts, nonfirst = decode_metadata(decode_dir / f"exact_{i}.pt")
        out.append(analyze(f"Opus decode 0415 i{i} T{rows[0]['T']}", rows, jobs, experts, nonfirst))
    dest = HERE / "results/work_geometry.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for r in out:
        print(f"WORK {r['label']} residual_sd={r['residual_sd_us']:.3f}us "
              f"total_R2={100 * r['r2_total']:.1f}% adjusted={100 * r['r2_total_adjusted']:.1f}% "
              f"nonfirst_jobs={r['nonfirst_jobs']}", flush=True)
        for name, value in r["r2_per_feature"].items():
            text = "n/a" if value is None else f"{100 * value:.1f}%"
            print(f"WORK_FEATURE {r['label']} {name} R2={text}", flush=True)
    print(f"WORK_WROTE {dest}", flush=True)


if __name__ == "__main__":
    main()
