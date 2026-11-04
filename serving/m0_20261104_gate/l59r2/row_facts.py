#!/usr/bin/env python3
"""L59.r2 analysis, part 1 (retained data only, no weights): the iso32 worst row (expert 17) as retained in the gate
batch's item JSON (`failing_dumps`): oracle, M0d and stock BF16 bit patterns, 4096 each.
  .venv/bin/python -I serving/m0_20261104_gate/l59r2/row_facts.py > serving/m0_20261104_gate/l59r2/row_facts.json"""
import json, sys
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[3]
ITEMS = REPO / "h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items"
d = json.loads((ITEMS / "L59.r2.json").read_text())
fd = d["failing_dumps"][0]
assert fd["case"] == "iso32" and fd["row"] == 17
bits = {k: torch.tensor(fd[k], dtype=torch.int16) for k in ("oracle", "m0d", "stock")}
val = {k: v.view(torch.bfloat16).double() for k, v in bits.items()}
def ordv(b):
    b = b.to(torch.int64); mag = b & 0x7FFF
    return torch.where(b < 0, -mag, mag)
o = {k: ordv(v) for k, v in bits.items()}
ref = val["oracle"]
norm = float(ref.norm())
dom = int(ref.abs().argmax())
sig = ref.abs() >= 2 ** -8 * ref.abs().max()
out = {"row": 17, "dominant": dom, "dominant_values": {k: float(val[k][dom]) for k in val}, "row_norm_oracle": norm,
       "share": float(ref[dom] ** 2 / ref.pow(2).sum())}
out["m0d_vs_stock_bit_equal_elements"] = int((bits["m0d"] == bits["stock"]).sum())
out["m0d_vs_stock_differing_idx"] = (bits["m0d"] != bits["stock"]).nonzero().flatten().tolist()[:40]
for arm in ("m0d", "stock"):
    dd = o[arm] - o["oracle"]
    m = torch.where(ref != 0, torch.sign(ref).long() * dd, o[arm].abs())
    others = torch.ones_like(sig); others[dom] = False
    delta = val[arm] - ref
    e_dom = float(delta[dom].abs()) / norm
    e_oth = float(delta[others].norm()) / norm
    hist = {str(int(k)): int((m[others] == k).sum()) for k in torch.unique(m[others]).tolist()}
    sig_o = sig & others
    out[arm] = {"dom_steps_signed_m": int(m[dom]), "row_rel": float(delta.norm()) / norm, "dominant_part": e_dom, "others_part": e_oth,
                "others_m_hist": hist, "others_sig_m_mean": float(m[sig_o].double().mean()),
                "others_sig_differing": int(((m != 0) & sig_o).sum()), "others_sig_away": int(((m > 0) & sig_o).sum()),
                "others_sig_toward": int(((m < 0) & sig_o).sum()),
                # the common-mode relative shift of the non-dominant significant elements (median of delta/ref)
                "others_sig_rel_shift_median": float((delta[sig_o] / ref[sig_o]).median()),
                "others_sig_rel_shift_mean": float((delta[sig_o] / ref[sig_o]).mean())}
# norm-factor prediction: if only z_dom changed by the kernel's relative change r_d, the RMS factor changes by
# (1 + s*((1+r_d)^2-1))^(-1/2) - 1 for the other elements (s = the dominant share of mean(z^2)).
s = out["share"]
r_d = float(val["m0d"][dom] / ref[dom]) - 1.0
out["norm_shift_prediction"] = {"dominant_rel_change": r_d, "predicted_others_rel_shift": (1 + s * ((1 + r_d) ** 2 - 1)) ** -0.5 - 1,
                                "note": "uses the BF16 oracle as a stand-in for the unrounded z; approximate"}
# one output grid step at the dominant element and the gate arithmetic
step = abs(float(torch.tensor([o["oracle"][dom] + 1]).abs().item()))
out["iso32_expert_bound"] = 2.8e-3
out["one_step_floor"] = (2 ** -6) / norm   # |ref[dom]| in [2,4): one step = 2^-6
print(json.dumps(out, indent=1))
