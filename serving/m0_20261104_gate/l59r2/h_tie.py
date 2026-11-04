#!/usr/bin/env python3
"""L59.r2 analysis, part 5 (CPU only): the GEMM1 near-tie that the FP32 models flip (a[1535]) and its lever on channel 401.
  OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun .venv/bin/python -I serving/m0_20261104_gate/l59r2/h_tie.py --weights /var/tmp/l59r2_w_XXXX"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace_l59r2 as TL  # noqa: E402
import trace_fp32 as TF  # noqa: E402
import philox as P  # noqa: E402
M = TL.M
ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
wdir = Path(ap.parse_args().weights)
val, err = P.normal(TL.SEED, TL.T * TL.H, 0, idx=np.arange(TL.ROW * TL.H, (TL.ROW + 1) * TL.H))
x = torch.tensor(val.astype(np.float32)).to(torch.bfloat16)
t13, s13 = TL.load(wdir, f"L59.e81.gate_up_proj")[0], TL.load(wdir, f"L59.e81.gate_up_proj_weight_scale")[0]
t2, s2 = TL.load(wdir, f"L59.e81.down_proj")[0], TL.load(wdir, f"L59.e81.down_proj_weight_scale")[0]
g13, g2 = TL.load(wdir, "L59.gate_up_proj_weight_scale_2"), TL.load(wdir, "L59.down_proj_weight_scale_2")
gs13, gs2 = M._stock_gate_global_scale(g13[81:82])[0], M._stock_down_global_scale(g2[81:82])[0]
D13, D2 = M._dequant(t13, s13, torch.ones(())), M._dequant(t2, s2, torch.ones(()))
xd = x.double()
acc64 = D13 @ xd
accs = {m: TF.acc_model(xd, D13, m) for m in ("seq_rn", "k16_rn", "k16_rz", "blas32")}
first64 = M._stock_first(acc64[None])[0]
diff = {m: (M._stock_first(v[None])[0] != first64).nonzero().flatten().tolist() for m, v in accs.items()}
out = {"first_rounding_differs_at": diff}
k = 1535
res = {}
for idx in sorted({i for v in diff.values() for i in v}):
    terms = D13[idx] * xd
    f64 = float(first64[idx])
    b = float(acc64[idx])
    # boundary between f64 and its neighbour on the side the FP32 models went
    lo_n, hi_n = TL.bf16_neighbors(f64)
    m32 = float(accs["seq_rn"][idx])
    side = hi_n if m32 > b else lo_n
    bnd = (f64 + side) / 2
    res[idx] = {"which": "gate" if idx < TL.I else "up", "channel": idx % TL.I, "acc64": b, "first64": f64, "boundary": bnd,
                "distance": abs(b - bnd), "acc_ulp": abs(side - f64), "distance_in_acc_ulps": abs(b - bnd) / abs(side - f64),
                "sum_abs_terms": float(terms.abs().sum()), "distance_over_fp32_scale": abs(b - bnd) / (2.0 ** -24 * float(terms.abs().sum())),
                "fp32_models_acc": {m: float(v[idx]) for m, v in accs.items()}}
out["near_ties"] = res
# the lever of a[1535] on channel 401: its term against the other terms of acc2[401]
base = TF.run(x, 0.13817888498306274, (D13, D2, gs13.double(), gs2.double(), (TL.load(wdir, "L59.post_expert_norm.weight") + 1.0).to(torch.bfloat16).double()), "fp64", "fp64", False)
a = base["a"][0]
w401 = D2[401]
contrib = (a * w401).abs()
ulp_a = torch.pow(2.0, torch.floor(torch.log2(a.abs().clamp_min(1e-30))) - 7)
lever = (ulp_a * w401).abs()
out["lever_on_401"] = {"a_1535": float(a[k]), "one_step_a_1535_x_w": float(lever[k]),
                       "rank_of_1535_by_one_step_lever": int((lever > lever[k]).sum()) + 1,
                       "largest_lever": float(lever.max()), "median_lever": float(lever.median()),
                       "distance_acc2_401_to_boundary": abs(float(base["acc2"][0, 401]) + 204.5),
                       "levers_above_distance": int((lever > abs(float(base["acc2"][0, 401]) + 204.5)).sum())}
print(json.dumps(out, indent=1))
(HERE / "h_tie.json").write_text(json.dumps(out, indent=1))
