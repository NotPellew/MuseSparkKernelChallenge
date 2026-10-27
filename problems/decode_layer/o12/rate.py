"""Lean routing failure-rate run on the candidate's own layer: per fresh seed one reference front (h, biased; they do
not depend on local_start), local_start = the busiest range (as case_fields), the layer (eager), then the judge's
check_routing on its experts and the KEEP statistic. usage: python rate.py <cand.py> "<case>" <n> <seed0>"""
import sys
import time

import torch

sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer")
import local_check as lc  # noqa: E402
import reference as R  # noqa: E402

cand, case_s, n, seed0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
w = R.generate_weights(R.WEIGHTS_SEED)
mod = lc.load_module(cand)
if hasattr(mod, "CZ_CORES"):
    mod.CZ_CORES = False
state = mod.prepare({k: v.clone() for k, v in w.items()})
fails, keeps, t0 = [], [], time.time()
for i in range(n):
    case = lc.parse_case(case_s, seed0 + i)
    data = R.generate_input(**{**case, "local_start": 0})
    with torch.no_grad():
        front = R.ref_front(data, w)
    ids = front["biased"].topk(R.TOP_K, dim=-1).indices
    pairs = torch.bincount((ids // R.LOCAL_EXPERTS).flatten(), minlength=R.N_EXPERTS // R.LOCAL_EXPERTS)
    ls = R.LOCAL_EXPERTS * int(pairs.argmax())
    data["local_start"].fill_(ls)
    out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    msg = R.check_routing(out[2], front["biased"], ls)
    best = front["biased"].topk(R.TOP_K, dim=-1)
    ninth = front["biased"].topk(R.TOP_K + 1, dim=-1).values[:, -1:]
    kept = (best.indices[:, :, None] == out[2].long()[:, None, :]).any(-1)
    lost = ((best.indices - ls) % R.N_EXPERTS < R.LOCAL_EXPERTS) & ~kept
    keeps.append(float((best.values - ninth)[lost].max()) if lost.any() else 0.0)
    if msg:
        fails.append((seed0 + i, msg))
        print(f"FAIL seed {seed0 + i}: {msg}", flush=True)
    del data, front
k = torch.tensor(keeps)
print(f"[rate] {cand} | {case_s} | seeds {seed0}..{seed0 + n - 1}: check_routing failures {len(fails)}/{n}; KEEP stat "
      f">0.015 {int((k > 0.015).sum())} >0.02 {int((k > 0.02).sum())} >0.025 {int((k > 0.025).sum())} "
      f">0.03 {int((k > 0.03).sum())} [{time.time() - t0:.0f}s]", flush=True)
