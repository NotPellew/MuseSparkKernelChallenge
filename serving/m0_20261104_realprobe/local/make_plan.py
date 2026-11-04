#!/usr/bin/env python3
"""THIS PC: build the pinned box fetch plan (manifest/fetch_plan.json) from manifest/tensor_map.json (deterministic).

Order = the order the stages consume the data (decision value first); the box fetcher works through it front to back:
  q1small  Q1 layers 1, 2, 31, 59: post-expert norm gain, both global scales [256,2] / [256], both input scales
  q3front  Q1 layers: pre-FFN norm, router weight + bias, pre-expert projection, pre-expert norm; 256 embedding rows
  q1       Q1 layers in serving order 1, 2, 31, 59 (round 3: the order Q1 runs the admission logic; layer 1 =
           serving's first NVFP4 layer on every rank) (layer-major, rank 0..7): the 4 expert
           tensors of the rank's 32 experts (864 MiB / rank)
  q2small  every other NVFP4 layer (1..60): the same small tensors as q1small
  q2scales 2 passes; per pass and per (layer, rank): one block of 4 consecutive experts (a seeded choice among the
           rank's 8 blocks), both scale tensors (8 + 4 MiB); a pass covers every layer before the next pass starts
Plan total must stay under PLAN_MAX (the fetcher's hard cap is 45e9 B; round 2, T3 decision 6: <= 45 GB allowed).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAN = ROOT / "manifest"
Q1_LAYERS = (1, 2, 31, 59)   # round 3 (T3 decision 4): serving order, layer 1 first
NVFP4_LAYERS = tuple(range(1, 61))
RANKS = tuple(range(8))
SMALL = ("post_expert_norm.weight", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2", "gate_up_proj_input_scale",
         "down_proj_input_scale")
BIG = ("gate_up_proj", "gate_up_proj_weight_scale", "down_proj", "down_proj_weight_scale")
FRONT = ("pre_feedforward_layernorm.weight", "mlp.gate.weight", "mlp.gate.e_score_correction_bias", "mlp.pre_expert_proj.weight",
         "mlp.pre_expert_norm.weight")
EMBED_ROWS = (20000, 256)
Q2_PASSES = 2
Q2_BLOCK = 4
SEED = 20261104
CAP = 45_000_000_000
PLAN_MAX = 44_000_000_000
PFX = "model.language_model.layers"


def main() -> int:
    tm = json.loads((MAN / "tensor_map.json").read_text())["tensors"]
    man_md5 = hashlib.md5((MAN / "PINNED_MANIFEST.json").read_bytes()).hexdigest()
    pinned = json.loads((MAN / "PINNED_MANIFEST.json").read_text())
    items = []

    def whole(group, iid, name, **extra):
        t = tm[name]
        items.append(dict(id=iid, group=group, tensor=name, file=t["file"], start=t["start"], end=t["end"], dtype=t["dtype"],
                          shape=t["shape"], **extra))

    def rows(group, iid, name, lo, hi, **extra):
        t = tm[name]
        per = (t["end"] - t["start"]) // t["shape"][0]
        assert per * t["shape"][0] == t["end"] - t["start"]
        items.append(dict(id=iid, group=group, tensor=name, file=t["file"], start=t["start"] + lo * per, end=t["start"] + hi * per,
                          dtype=t["dtype"], shape=[hi - lo] + t["shape"][1:], rows=[lo, hi], **extra))

    def small(group, L):
        for s in SMALL:
            whole(group, f"L{L}.{s}", f"{PFX}.{L}.mlp.experts.{s}", layer=L)

    for L in Q1_LAYERS:
        small("q1small", L)
    for L in Q1_LAYERS:
        for s in FRONT:
            whole("q3front", f"L{L}.{s.replace('mlp.', '')}", f"{PFX}.{L}.{s}", layer=L)
    rows("q3front", f"embed.r{EMBED_ROWS[0]}-{EMBED_ROWS[0] + EMBED_ROWS[1]}", "model.language_model.embed_tokens.weight",
         EMBED_ROWS[0], EMBED_ROWS[0] + EMBED_ROWS[1])
    for L in Q1_LAYERS:
        for r in RANKS:
            for s in BIG:
                rows("q1", f"L{L}.r{r}.{s}", f"{PFX}.{L}.mlp.experts.{s}", 32 * r, 32 * r + 32, layer=L, rank=r)
    others = [L for L in NVFP4_LAYERS if L not in Q1_LAYERS]
    for L in others:
        small("q2small", L)
    rng = random.Random(SEED)
    choice = {(L, r): rng.sample(range(32 // Q2_BLOCK), Q2_PASSES) for L in others for r in RANKS}
    for k in range(Q2_PASSES):
        for L in others:
            for r in RANKS:
                e0 = 32 * r + Q2_BLOCK * choice[(L, r)][k]
                for s in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
                    rows("q2scales", f"L{L}.p{k}.e{e0}-{e0 + Q2_BLOCK}.{s}", f"{PFX}.{L}.mlp.experts.{s}", e0, e0 + Q2_BLOCK,
                         layer=L, rank=r, q2pass=k)
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate item ids"
    files = {f["path"] for f in pinned["files"]}
    assert all(it["file"] in files for it in items)
    groups = {}
    for it in items:
        g = groups.setdefault(it["group"], [0, 0])
        g[0] += 1
        g[1] += it["end"] - it["start"]
    total = sum(it["end"] - it["start"] for it in items)
    assert total <= PLAN_MAX, total
    plan = {"version": 1, "manifest_md5": man_md5, "tensor_map_md5": hashlib.md5((MAN / "tensor_map.json").read_bytes()).hexdigest(),
            "mirror": pinned["box_mirror"], "official": pinned["official"], "cap_bytes": CAP, "total_bytes": total,
            "q1_layers": list(Q1_LAYERS), "q2_passes": Q2_PASSES, "q2_block": Q2_BLOCK, "seed": SEED, "embed_rows": list(EMBED_ROWS),
            "groups": {g: {"items": n, "bytes": b} for g, (n, b) in groups.items()}, "items": items}
    (MAN / "fetch_plan.json").write_text(json.dumps(plan, indent=0))
    for g, (n, b) in groups.items():
        print(f"{g:9s} {n:5d} items {b / 1e9:8.3f} GB")
    print(f"total     {len(items):5d} items {total / 1e9:8.3f} GB (cap {CAP / 1e9:.1f} GB, plan max {PLAN_MAX / 1e9:.1f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
