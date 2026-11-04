#!/usr/bin/env python3
"""Offline, report-only analysis of the 8-GPU numerics captures (T3 round 7 item 6; Kimi r6 section 2).

  python3 serving/m0_20261103/box/numerics_capture/analyze.py --arm stock=DIR --arm m0c=DIR [--ckpt MODEL_DIR]
      [--layers all|1,31,60] [--device cuda|cpu] [--replay --variant m0c --replay-layers 2,31,59] --out REPORT.json

Inputs: the capture directories that capture_hook.py wrote (one per server arm, one rank*_pid* subdirectory per
process), the real checkpoint (safetensors index) for the expert tensors, and optionally the candidate module.
Per arm and layer it reports, in FP64 with refmath.py (independent of the candidate module):
  coverage   every NVFP4 layer index (1..60) on every EP rank: weight records, forward calls, samples, fast / stock
  regime     post-norm row RMS of every eager call (pooled log2 histogram: min / p0.001 / p0.5 / p0.99 / max, counts
             below 2^-4 / 2^-6 / 2^-8 / 2^-10), the pre-expert norm's gain quantiles and eps
  mechanism  on the sampled rows: gate/up and down accumulators (true units, block scales, no global scale): share
             below 2^-7 (stock's subnormal first rounding), |acc| quantiles, per local expert
  paired     the arm's captured local output vs the exact model O and the stock-scale model Os: bit-identical
             shares, batch / worst-row rel L2, and the recovery (O != out AND Os == out) / (O != out)
  replay     (--replay, H200 + judge image): stock Marlin and the candidate rebuilt from the same weights and run on
             every arm's captured inputs, so stock / candidate / O / Os are compared on IDENTICAL inputs
A layer's weights are used only if their raw-byte checksums equal the ones its server recorded at load (else the layer
is reported 'unverified' and skipped). Report only: never a pass / fail gate; exit 0 once a report is written.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import refmath as R  # noqa: E402
from capture_hook import EXPERT_TENSORS, HIST_LO, HIST_N, HIST_STEP  # noqa: E402

NVFP4_LAYERS = tuple(range(1, 61))     # MEASURED in serving/REAL_WEIGHTS_2026-10-27.md: layers 1-60 hold NVFP4 experts
OFFSETS = tuple(range(0, 256, 32))
RMS_THRESHOLDS = (-4, -6, -8, -10)    # log2 of the absolute post-norm row-RMS levels counted


# -------------------------------------------------------------------- loading
def load_arm(root: str) -> list:
    """One record per process directory: its weights / norms / summaries / samples / errors."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "rank*_pid*"))):
        def lines(name):
            p = os.path.join(d, name)
            return [json.loads(x) for x in open(p)] if os.path.exists(p) else []
        meta = json.load(open(os.path.join(d, "meta.json"))) if os.path.exists(os.path.join(d, "meta.json")) else {}
        out.append({"dir": d, "meta": meta, "weights": {r["L"]: r for r in lines("weights.jsonl")},
                    "norms": {r["L"]: r for r in lines("norms.jsonl")}, "summary": lines("summary.jsonl"),
                    "errors": lines("errors.jsonl"),
                    "samples": sorted(glob.glob(os.path.join(d, "sample_L*_c*.pt")))})
    return out


def coverage(procs: list) -> dict:
    """Per process with expert layers: NVFP4 layer indices with weight records / calls / samples, and fast or stock."""
    rows, problems = [], []
    for p in procs:
        if not p["weights"]:
            continue
        offs = {r["offset"] for r in p["weights"].values()}
        calls = {}
        for s in p["summary"]:
            calls.setdefault(s["L"], set()).add(bool(s["fast"]))
        sampled = sorted({int(re.search(r"sample_L(-?\d+)_", s).group(1)) for s in p["samples"]})
        missing = [L for L in NVFP4_LAYERS if L not in p["weights"]]
        others = sorted(L for L in p["weights"] if L >= 1000)   # a second model's MoE layers in this process (e.g. a draft)
        stock_layers = sorted(L for L, f in calls.items() if f == {False})
        rows.append({"dir": os.path.basename(p["dir"]), "rank": p["meta"].get("rank"), "offsets": sorted(offs),
                     "weight_layers": len(p["weights"]), "missing_layers": missing, "called_layers": len(calls),
                     "sampled_layers": len(sampled), "stock_path_layers": stock_layers, "other_model_layers": others,
                     "errors": len(p["errors"])})
        if missing:
            problems.append(f"{os.path.basename(p['dir'])}: no weight record for layers {missing[:8]}")
    ranks = sorted(o for r in rows for o in r["offsets"])
    if ranks != list(OFFSETS):
        problems.append(f"EP offsets seen {ranks}, want {list(OFFSETS)} once each")
    return {"processes": rows, "problems": problems}


def pooled_hist(summaries: list) -> dict:
    """Sum the per-call log2 histograms of one layer; quantiles at bin lower edges (2^0.25 resolution)."""
    counts = [0] * HIST_N
    zero = n = 0
    lo, hi = math.inf, -math.inf
    for s in summaries:
        for k, c in s["hist"].items():
            counts[int(k)] += c
        zero += s["zero"]
        n += s["n"]
        if s["min"] is not None:
            lo, hi = min(lo, s["min"]), max(hi, s["max"])
    if not n:
        return {"n": 0}
    def edge(i):
        return 2.0 ** (HIST_LO + i * HIST_STEP)
    def q(p):
        target, run = p * (n - 1), zero
        if target < zero:
            return 0.0
        for i, c in enumerate(counts):
            run += c
            if run > target:
                return edge(i)
        return hi
    below = {f"2^{t}": zero + sum(counts[: int((t - HIST_LO) / HIST_STEP)]) for t in RMS_THRESHOLDS}
    return {"n": n, "zero": zero, "min": lo, "p0.001": q(0.001), "p0.5": q(0.5), "p0.99": q(0.99), "max": hi, "below": below}


def regime(procs: list) -> dict:
    out = {}
    for L in sorted({s["L"] for p in procs for s in p["summary"]}):
        rec = pooled_hist([s for p in procs for s in p["summary"] if s["L"] == L])
        norm = next((p["norms"][L] for p in procs if L in p["norms"]), {})
        rec["pre_norm"] = norm.get("pre")
        rec["post_norm"] = norm.get("post")
        out[L] = rec
    return out


# -------------------------------------------------------------------- weights
ST_DTYPES = {"U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16,
             "F16": torch.float16, "F32": torch.float32, "I32": torch.int32, "I64": torch.int64}


def st_slice(path: str, key: str, start: int, stop: int) -> torch.Tensor:
    """Rows [start, stop) of one safetensors tensor, reading only those bytes (no safetensors dependency)."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        info = json.loads(fh.read(n))[key]
        dt, shape = ST_DTYPES[info["dtype"]], info["shape"]
        stop = min(stop, shape[0])
        if stop <= start:
            return torch.empty((0, *shape[1:]), dtype=dt)
        row = math.prod(shape[1:]) * torch.empty((), dtype=dt).element_size()
        fh.seek(8 + n + info["data_offsets"][0] + start * row)
        data = fh.read((stop - start) * row)
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dt).reshape(stop - start, *shape[1:]).clone()


def checkpoint_tensors(ckpt: str, L: int, prefix, offset: int, n_local: int) -> tuple:
    """The six expert tensors of layer L sliced to [offset, offset + n_local), or (None, reason)."""
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    found = {}
    for name in EXPERT_TENSORS:
        keys = [k for k in index if prefix and k.startswith(prefix + ".experts.") and k.endswith("experts." + name)]
        if len(keys) != 1:
            keys = [k for k in index if re.search(rf"(^|\.)layers\.{L}\.(.+\.)?experts\.{name}$", k)]
        if len(keys) != 1:
            return None, f"{name}: {len(keys)} checkpoint keys"
        found[name] = st_slice(os.path.join(ckpt, index[keys[0]]), keys[0], offset, offset + n_local)
    return found, None


def layer_weights(proc: dict, L: int, ckpt) -> tuple:
    """(weights dict, None) when the tensors' checksums equal the server's record, else (None, reason)."""
    rec = proc["weights"].get(L)
    if rec is None:
        return None, "no weight record"
    cap = os.path.join(proc["dir"], f"weights_L{L:02d}.pt")
    if os.path.exists(cap):
        w = torch.load(cap, map_location="cpu")
        found = {k: w[k] for k in EXPERT_TENSORS if k in w}
    elif ckpt:
        found, why = checkpoint_tensors(ckpt, L, rec.get("prefix"), rec["offset"], rec["n_local"])
        if found is None:
            return None, why
    else:
        return None, "no captured weights and no --ckpt"
    for name, info in rec["tensors"].items():
        if name not in found or R.tensor_checksum(found[name]) != info["checksum"]:
            return None, f"{name}: checksum differs from the server's record (mapping not verified)"
    return found, None


# -------------------------------------------------------------------- per layer
class AccStats:
    """|acc| histogram and below-2^-7 counts per GEMM, per local expert."""

    def __init__(self):
        self.h = {"gemm1": [0] * HIST_N, "gemm2": [0] * HIST_N}
        self.n = {"gemm1": 0, "gemm2": 0}
        self.sub = {"gemm1": 0, "gemm2": 0}
        self.per_expert = {}

    def add(self, le: int, acc1, acc2) -> None:
        for tag, acc in (("gemm1", acc1), ("gemm2", acc2)):
            a = acc.abs().reshape(-1)
            nz = a[a > 0]
            if nz.numel():
                idx = ((torch.log2(nz) - HIST_LO) / HIST_STEP).floor().clamp(0, HIST_N - 1).long()
                for i, c in enumerate(torch.bincount(idx, minlength=HIST_N).tolist()):
                    self.h[tag][i] += c
            sub = int((a < R.SUB_ACC).sum())
            self.n[tag] += a.numel()
            self.sub[tag] += sub
            pe = self.per_expert.setdefault(le, {"gemm1": [0, 0], "gemm2": [0, 0]})
            pe[tag][0] += sub
            pe[tag][1] += a.numel()

    def report(self) -> dict:
        out = {}
        for tag in ("gemm1", "gemm2"):
            n = self.n[tag]
            out[tag] = {"n": n, "share_below_2^-7": self.sub[tag] / n if n else None}
        out["per_expert_gemm2_share"] = {le: v["gemm2"][0] / v["gemm2"][1] for le, v in sorted(self.per_expert.items()) if v["gemm2"][1]}
        return out


def paired(out, o, os_) -> dict:
    """The arm's captured output vs O and Os, plus the recovery of O's disagreements by Os."""
    d_o = out.view(torch.int16) != o.view(torch.int16)
    d_os = out.view(torch.int16) != os_.view(torch.int16)
    n_o = int(d_o.sum())
    return {"n": int(out.numel()), "bit_vs_O": R.bit_share(out, o), "bit_vs_Os": R.bit_share(out, os_),
            "rel_vs_O": R.rel_l2(out, o), "rel_vs_Os": R.rel_l2(out, os_), "row_vs_O": R.worst_row(out, o),
            "row_vs_Os": R.worst_row(out, os_), "O_ne_out": n_o, "O_ne_out_and_Os_eq_out": int((d_o & ~d_os).sum()),
            "recovery": int((d_o & ~d_os).sum()) / n_o if n_o else None}


def run_models(samples: list, w: dict, gs13, gs2, eff, eps: float, offset: int, n_local: int, device, stats: AccStats) -> list:
    """O and Os for every sample of one (process, layer), expert-outer so each expert is dequantized once."""
    acc = {k: [torch.zeros((s["x"].shape[0], s["x"].shape[1]), dtype=torch.float64, device=device) for s in samples]
           for k in ("exact", "stock")}
    effd = eff.to(device, torch.float64)
    for le in range(n_local):
        routed = []
        for si, s in enumerate(samples):
            tok, slot = (s["ids"].long() == offset + le).nonzero(as_tuple=True)
            if tok.numel():
                routed.append((si, tok.to(device), slot.to(device)))
        if not routed:
            continue
        w13 = R.dequant(w["gate_up_proj"][le].to(device), w["gate_up_proj_weight_scale"][le].to(device))
        w2 = R.dequant(w["down_proj"][le].to(device), w["down_proj_weight_scale"][le].to(device))
        for si, tok, slot in routed:
            x = samples[si]["x"].to(device, torch.float64)[tok]
            tw = samples[si]["tw"].to(device, torch.float64)[tok, slot].unsqueeze(1)
            for mode in ("exact", "stock"):
                z, a1, a2 = R.expert_forward(x, w13, w2, float(gs13[le]), float(gs2[le]), effd, eps, mode)
                if mode == "exact":
                    stats.add(le, a1, a2)
                acc[mode][si].index_add_(0, tok, z * tw)
        del w13, w2
    return [(R.bf16_round(acc["exact"][i]).to(torch.bfloat16).cpu(), R.bf16_round(acc["stock"][i]).to(torch.bfloat16).cpu())
            for i in range(len(samples))]


def analyze_layer(proc: dict, L: int, ckpt, device, *, keep: bool = False) -> dict:
    w, why = layer_weights(proc, L, ckpt)
    if w is None:
        return {"verified": False, "reason": why}
    gsp = torch.load(os.path.join(proc["dir"], f"gscale_L{L:02d}.pt"), map_location="cpu")
    gs13, gs2 = R.stock_global_scales(gsp["gate_up_proj_weight_scale_2"], gsp["down_proj_weight_scale_2"])
    pn = torch.load(os.path.join(proc["dir"], f"postnorm_L{L:02d}.pt"), map_location="cpu")
    files = [s for s in proc["samples"] if re.search(rf"sample_L{L:02d}_c", s)]
    samples = [torch.load(f, map_location="cpu") for f in files]
    if not samples:
        return {"verified": True, "samples": 0}
    rec = proc["weights"][L]
    stats = AccStats()
    models = run_models(samples, w, gs13, gs2, pn["eff_bf16"], float(pn["eps"]), rec["offset"], rec["n_local"], device, stats)
    out = torch.cat([s["out"] for s in samples])
    o = torch.cat([m[0] for m in models])
    os_ = torch.cat([m[1] for m in models])
    res = {"verified": True, "samples": len(samples), "rows": int(out.shape[0]), "fast": sorted({bool(s["fast"]) for s in samples}),
           "mechanism": stats.report(), "paired": paired(out, o, os_)}
    if keep:  # replay layers only: the weights are ~0.86 GiB per (layer, rank)
        res["_tensors"] = {"offset": rec["offset"], "x": torch.cat([s["x"] for s in samples]), "ids": torch.cat([s["ids"] for s in samples]),
                           "tw": torch.cat([s["tw"] for s in samples]), "out": out, "O": o, "Os": os_, "weights": w, "gs": gsp,
                           "postnorm": pn}
    return res


# -------------------------------------------------------------------- driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=CAPTURE_DIR (repeatable)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--variant", default="m0c")
    ap.add_argument("--replay-layers", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    arms = dict(x.split("=", 1) for x in a.arm)
    sel = None if a.layers == "all" else {int(x) for x in a.layers.split(",") if x}
    replay_layers = {int(x) for x in (a.replay_layers or "2,31,59").split(",") if x} if a.replay else set()
    report = {"note": "report only (T3 round 7 item 6); never a pass / fail gate", "arms": {}, "problems": []}
    kept = {}
    for name, root in arms.items():
        procs = load_arm(root)
        arm = {"root": root, "coverage": coverage(procs), "regime": regime(procs), "layers": {}}
        report["problems"] += [f"{name}: {p}" for p in arm["coverage"]["problems"]]
        for p in procs:
            for L in sorted(p["weights"]):
                if L < 0 or (sel is not None and L not in sel):
                    continue
                res = analyze_layer(p, L, a.ckpt, a.device, keep=L in replay_layers)
                if "_tensors" in res:
                    kept[(name, os.path.basename(p["dir"]), L)] = res.pop("_tensors")
                arm["layers"][f"{os.path.basename(p['dir'])}/L{L:02d}"] = res
        report["arms"][name] = arm
        print_arm(name, arm)
    if a.replay:
        import replay
        report["replay"] = replay.run(kept, variant=a.variant)
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    print(f"NUMERICS_REPORT written {a.out} ({len(report['problems'])} coverage problems; report only)")
    return 0


def print_arm(name: str, arm: dict) -> None:
    cov = arm["coverage"]["processes"]
    print(f"## arm {name}: {len(cov)} expert processes, offsets {sorted(o for r in cov for o in r['offsets'])}")
    sub = [(k, v["mechanism"]["gemm2"]["share_below_2^-7"]) for k, v in arm["layers"].items() if v.get("mechanism")]
    unv = [k for k, v in arm["layers"].items() if not v.get("verified")]
    if sub:
        worst = max(sub, key=lambda kv: kv[1] or 0)
        print(f"   down-GEMM accumulators below 2^-7: worst {worst[1]:.4f} at {worst[0]}; layers analyzed {len(sub)}")
    if unv:
        print(f"   unverified layers ({len(unv)}): {unv[:6]}")
    rec = [v["paired"]["recovery"] for v in arm["layers"].values() if v.get("paired") and v["paired"]["recovery"] is not None]
    if rec:
        print(f"   recovery of O-vs-out disagreements by Os: min {min(rec):.3f} over {len(rec)} layers")


if __name__ == "__main__":
    sys.exit(main())
