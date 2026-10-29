#!/usr/bin/env python3
"""Extra weight re-reads from split experts (CPU only). Rule from the kernel source:
  WGS builds (T >= 32): an expert with n > FT_T=64 tokens -> ceil(n/64) jobs (cand_vj_np2b.py l.5929, OKC_FT_T 64)
  MID build (T = 16, OKC_SPLIT=1): an expert with n > SK_T=8 tokens -> ceil(n/8) skinny jobs (l.5915, 5932)
  TINY (T = 1, 8): no split.
extra reads = sum over touched local experts of (jobs - 1).
(1) decode-layer exact routings: problems/decode_layer/moegap/results/exact_{i}.pt  [MEASURED inputs]
(2) standalone MoE: 200 CPU seeds of reference.generate_input (same distribution as the judge; the GPU RNG picks
    different concrete routings, so these are distribution stats)  [MODELED]
Run: .venv/bin/python dev/research/tools/split_reread_counts.py   -> dev/research/split_reread_counts.json"""
import json, os, statistics, sys
import torch
R = os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + "/../../..")
def chunk(T): return 8 if T == 16 else (64 if T >= 32 else None)
def extra(counts, ch): return 0 if ch is None else sum((n + ch - 1) // ch - 1 for n in counts if n)
out = {"decode": {}, "standalone": {}}
names = {2: "d16s", 3: "d16f", 4: "d32s", 5: "d32f", 8: "v128s", 9: "v128f", 10: "v256s", 11: "v256f"}
for i, nm in names.items():
    d = torch.load(f"{R}/problems/decode_layer/moegap/results/exact_{i}.pt", map_location="cpu", weights_only=False)
    ids = d["ids"]; T = ids.shape[0]
    c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
    out["decode"][nm] = dict(T=T, extra=extra(c, chunk(T)), max_count=max(c), top=sorted(c, reverse=True)[:4])
for nm in ("d1s", "d1f", "v8s", "v8f"): out["decode"][nm] = dict(T=1 if nm[1] == "1" else 8, extra=0, note="TINY build, no split")
sys.path.insert(0, f"{R}/problems/moe_w4a16"); import reference
for bs in (1, 8, 16, 32, 128, 256):
    ex = []
    for sd in range(200):
        ids = reference.generate_input(bs, "ep8", seed=sd, dist="normal", device="cpu")["topk_ids"]
        c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
        ex.append(extra(c, chunk(bs) if bs != 8 else None))
    out["standalone"][bs] = dict(mean=statistics.mean(ex), median=statistics.median(ex), frac_pos=sum(e > 0 for e in ex) / 200, max=max(ex))
json.dump(out, open(f"{R}/dev/research/split_reread_counts.json", "w"), indent=1)
print(json.dumps(out, indent=1))
