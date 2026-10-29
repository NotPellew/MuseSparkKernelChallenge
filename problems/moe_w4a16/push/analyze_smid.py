#!/usr/bin/env python3
import statistics

import numpy as np

import split_geometry as sg

FEATURES = (
    "assigned_cost", "token_stage_sum", "job_switches", "expert_switches",
    "nonfirst_chunk_stages", "finisher_proxy", "lead_stages", "trail_stages",
)


def counts(packed):
    return [(packed >> (8 * k)) & 255 for k in range(8)]


def values(rows, name):
    if name == "assigned_cost":
        return np.array([sum(a * b for a, b in zip(sg.CA, counts(r["packA"]))) for r in rows], dtype=float)
    return np.array([r[name] for r in rows], dtype=float)


def residual_by_seed(rows, metric, group):
    y = np.array([r[metric] for r in rows], dtype=float)
    residual = y.copy()
    for value in sorted({r[group] for r in rows}):
        idx = np.array([r[group] == value for r in rows])
        residual[idx] -= residual[idx].mean()
    return residual


def categorical_r2(rows, residual, key):
    total = float(np.sum(residual ** 2))
    if total == 0:
        return None
    explained = 0.0
    for value in sorted({r[key] for r in rows}):
        idx = np.array([r[key] == value for r in rows])
        explained += float(idx.sum() * residual[idx].mean() ** 2)
    return explained / total


def feature_r2(residual, x):
    if np.std(x) == 0 or np.sum(residual ** 2) == 0:
        return None
    design = np.column_stack([np.ones(len(x)), x])
    pred = design @ np.linalg.lstsq(design, residual, rcond=None)[0]
    return 1.0 - float(np.sum((residual - pred) ** 2) / np.sum(residual ** 2))


def work_r2(rows, residual):
    xs = [values(rows, name) for name in FEATURES]
    xs = [x for x in xs if np.std(x) > 0]
    design = np.column_stack([np.ones(len(rows))] + xs)
    pred = design @ np.linalg.lstsq(design, residual, rcond=None)[0]
    return 1.0 - float(np.sum((residual - pred) ** 2) / np.sum(residual ** 2))


def pair_corr(rows, residual, key, group):
    groups = sorted({r[group] for r in rows})
    vectors = []
    for value in groups:
        subset = [(i, r) for i, r in enumerate(rows) if r[group] == value]
        mapping = {r[key]: residual[i] for i, r in subset}
        vectors.append(mapping)
    shared = sorted(set.intersection(*(set(v) for v in vectors)))
    corrs = []
    for i, a in enumerate(vectors):
        for b in vectors[i + 1:]:
            x = np.array([a[k] for k in shared])
            y = np.array([b[k] for k in shared])
            if np.std(x) and np.std(y):
                corrs.append(float(np.corrcoef(x, y)[0, 1]))
    return statistics.median(corrs) if corrs else None


def analyze(records):
    summaries = []
    for bs in (128, 256):
        for mode in ("same", "different"):
            for metric in ("A_us", "A_end_us", "B_end_us"):
                rows = [r for r in records if r["bs"] == bs and r["mode"] == mode]
                if not rows:
                    continue
                group = "rep" if mode == "same" else "seed"
                residual = residual_by_seed(rows, metric, group)
                per_feature = {name: feature_r2(residual, values(rows, name)) for name in FEATURES}
                valid = {k: v for k, v in per_feature.items() if v is not None}
                row = {
                    "bs": bs, "mode": mode, "metric": metric,
                    "r2_sm": categorical_r2(rows, residual, "smid"),
                    "r2_cta": categorical_r2(rows, residual, "cta"),
                    "r2_work": work_r2(rows, residual),
                    "sm_pair_corr": pair_corr(rows, residual, "smid", group),
                    "cta_pair_corr": pair_corr(rows, residual, "cta", group),
                    "r2_per_feature": per_feature,
                    "top_feature": max(valid, key=valid.get) if valid else None,
                    "top_feature_r2": max(valid.values()) if valid else None,
                }
                summaries.append(row)
                print(f"SMID_TABLE bs{bs} {mode} {metric} "
                      f"R2_SM={row['r2_sm']:.3f} R2_WORK={row['r2_work']:.3f} R2_CTA={row['r2_cta']:.3f} "
                      f"SM_pair_corr={row['sm_pair_corr']:.3f} CTA_pair_corr={row['cta_pair_corr']:.3f} "
                      f"top={row['top_feature']}:{row['top_feature_r2']:.3f}", flush=True)
    return summaries


if __name__ == "__main__":
    import json
    import pathlib
    path = pathlib.Path(__file__).resolve().parents[2] / "h200/results/kimi_mp5/smid.json"
    payload = json.loads(path.read_text())
    analyze(payload["records"])
