#!/usr/bin/env python3
import importlib.util
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("moe_constant_wgs_fit", os.path.join(HERE, "cand_const_phase.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.MAIN_DEFINES = tuple(mod.MAIN_DEFINES) + ("-DOKC_DEBUG=1", "-DOKC_WGSFIT=1")
weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
G = state["grid"]
flush = torch.ones(64 * 1024, 1024, device="cuda", dtype=torch.int32)
records = []
for bs in (32, 128, 256):
    data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")
    defs = tuple(mod._main_defines(state["sfx"])) + state["sfx"]
    ext = mod._ext(defs)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
    dbg = torch.zeros(G * 40, dtype=torch.int64, device="cuda")
    scratch = list(state["scratch"]) + [dbg]

    def fn():
        ext.okc_run(state["w"], scratch, x, ids, tw, out, 0, 32, G)

    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for rep in range(5):
        dbg.zero_()
        flush.add_(1)
        graph.replay()
        torch.cuda.synchronize()
        tt = dbg[:G * 8].view(G, 8).cpu().numpy()
        for cta in range(G):
            records.append({
                "bs": bs, "rep": rep, "cta": cta,
                "A_us": float(tt[cta, 2] - tt[cta, 1]) / 1000.0,
                "B_us": float(tt[cta, 3] - tt[cta, 2]) / 1000.0,
                "packA": int(tt[cta, 6]), "packB": int(tt[cta, 7]),
            })
    ok, msg = reference.check_implementation(data, out, weights)
    if not ok:
        raise SystemExit(f"WGSFIT bs{bs} reference failed: {msg}")
    del graph
    torch.cuda.empty_cache()

out_path = os.path.join(HERE, "results", "wgs_fit_records.json")
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    json.dump(records, f)


def counts(packed):
    return [(packed >> (8 * i)) & 255 for i in range(8)]


for phase in ("A", "B"):
    print(f"WGSFIT_PHASE {phase}", flush=True)
    for bs in (32, 128, 256, 0):
        rows = [r for r in records if bs == 0 or r["bs"] == bs]
        X = np.array([[1.0] + counts(r[f"pack{phase}"]) for r in rows])
        y = np.array([r[f"{phase}_us"] for r in rows])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ coef
        residual = y - pred
        label = "all" if bs == 0 else f"bs{bs}"
        print(f"WGSFIT_FIT {label} coef={coef.tolist()} rmse={float(np.sqrt(np.mean(residual**2))):.4f} "
              f"resid_p90={float(np.percentile(residual, 90)):.4f} resid_max={float(residual.max()):.4f}", flush=True)
        if bs == 0:
            worst = sorted(rows, key=lambda r: r[f"{phase}_us"], reverse=True)[:12]
            for r in worst:
                print(f"WGSFIT_WORST {phase} bs{r['bs']} rep{r['rep']} cta{r['cta']} us={r[f'{phase}_us']:.3f} "
                      f"counts={counts(r[f'pack{phase}'])}", flush=True)
print(f"WGSFIT_DONE {out_path}", flush=True)
