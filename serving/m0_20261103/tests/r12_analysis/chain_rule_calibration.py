#!/usr/bin/env python3
"""Round 12, item 2: calibrate the chain test's A/A rule before any run. The M0c FP64 oracle as the MoE (judge image,
sm_120), the startup stage's weights / routing, T8 (the MEASURED nondeterministic bucket: synced spread 1.32e-4 per
layer). Each "replay" is a fresh 60-layer chain with an independent +-1-ulp flip pattern of 1.32e-4 rel L2 on EVERY
layer's MoE output (a nondeterministic kernel, no race). 40 replays per chain variant; random splits into 20 "synced"
and 20 "queued" replays give the no-race distribution of the per-layer statistic Q_l / max(S_l, floor)
(S_l = max rel(s_i[l], s_0[l]), Q_l = max rel(q_j[l], s_0[l])). Power: the same with a race injected into the queued
replays (one phase-B unit's 256-column slice of one token row zeroed, or added twice, at layer k). The statistic is taken
on each layer's MoE output, as m0_box.py's chain_rule does (its residual-chain input is RMSNorm(h)).
Round 13 correction (Sol R12-S2): the receipt tests/out/r12_chain_rule_calibration.* was made with the round-12 flip_to,
which drew the SAME pattern at every layer of a replay (it never advanced the replay's generator) and did not retain
the achieved errors: it is a correlated-perturbation example, and its "independent pattern per layer" claim is
withdrawn. flip_to is fixed (chain_amplification.py) and the achieved errors are now kept (res["injected"]); not re-run,
because since round 13 rules A / B are reported only (the gate is bit-exact).
"""
import json
import random
import sys

import torch

sys.path.insert(0, "/work/serving/m0_20261103/box")
sys.path.insert(0, "/work/serving/m0_20261103/tests/r12_analysis")
import m0_box as B  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
import chain_amplification as CA  # noqa: E402  (reuses its layers / oracle / flip model; its __main__ part is guarded below)

N, L, T = 40, CA.L, 8
x0, ids, tw = B.serving_input(T, 0, 600 + T)


INJECTED = []   # round 13 (Sol R12-S2): every achieved injection error is retained (flip_to now advances gen per layer)


def replay(kind, seed, race=None):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ys, hs = [], []
    y, h = x0, x0
    for i in range(L):
        inp = y if kind == "raw" else CA.rmsnorm(h)
        out = CA.moe(i, inp, ids, tw)
        out, achieved, _ = CA.flip_to(out, CA.TARGET, gen)
        INJECTED.append(float(achieved))
        if race is not None and race[0] == i:
            out = race[1](out)
        if kind == "raw":
            y = out
            ys.append(y)
        else:
            h = (h.float() + out.float()).to(torch.bfloat16)
            ys.append(out)
            hs.append(h)
    return ys   # every layer's MoE output: the tensors the box's rule A compares, in both chain structures


def zero_slice(out):
    o = out.clone()
    o[0, 1024:1280] = 0
    return o


def double_slice(out):
    o = out.clone()
    o[0, 1024:1280] = (o[0, 1024:1280].float() * 2).to(torch.bfloat16)
    return o


def stats(S, Q, floor):
    per = []
    for l in range(L):
        s = max(B.rel(r[l], S[0][l]) for r in S[1:])
        q = max(B.rel(r[l], S[0][l]) for r in Q)
        per.append((s, q, q / max(s, floor)))
    return per


res = {"T": T, "replays": N, "target": CA.TARGET, "variants": {}}
for kind in ("raw", "residual"):
    reps = [replay(kind, 1000 + r) for r in range(N)]
    ratios = {f: [] for f in (1e-4, 1e-3)}
    prof = None
    rng = random.Random(7)
    for split in range(200):
        idx = list(range(N))
        rng.shuffle(idx)
        S, Q = [reps[i] for i in idx[:20]], [reps[i] for i in idx[20:]]
        for f in ratios:
            per = stats(S, Q, f)
            ratios[f].append(max(p[2] for p in per))
            if prof is None and f == 1e-3:
                prof = per
    power = {}
    for lk in (0, 9, 29, 59):
        for name, fn in (("zero one 256-column slice", zero_slice), ("double one 256-column slice", double_slice)):
            Q = [replay(kind, 5000 + r, race=(lk, fn)) for r in range(4)]
            per = stats(reps[:20], Q, 1e-3)
            power[f"layer {lk + 1}: {name}"] = {"max_ratio": max(p[2] for p in per), "ratio_at_race_layer": per[lk][2],
                                                "first_layer_ratio_above_4": next((l + 1 for l, p in enumerate(per) if p[2] > 4), None)}
    q = {f: sorted(v) for f, v in ratios.items()}
    res["variants"][kind] = {"no_race_max_ratio_over_layers": {str(f): {"median": v[len(v) // 2], "p99": v[int(0.99 * (len(v) - 1))],
                                                                         "max": v[-1], "share_above_4": sum(1 for x in v if x > 4) / len(v)}
                                                                  for f, v in q.items()},
                             "synced_spread_profile": [p[0] for p in prof][::3], "queued_spread_profile": [p[1] for p in prof][::3],
                             "power": power}
    print(f"{kind}: no race, max over 60 layers of Q/max(S, floor) over 200 splits: "
          + "; ".join(f"floor {f:g}: median {v[len(v)//2]:.2f} p99 {v[int(0.99*(len(v)-1))]:.2f} max {v[-1]:.2f}" for f, v in q.items())
          + f" | synced spread at layers 1/10/30/60: {prof[0][0]:.2e} {prof[9][0]:.2e} {prof[29][0]:.2e} {prof[59][0]:.2e}", flush=True)
    for k, v in power.items():
        print(f"   race {k}: ratio at that layer {v['ratio_at_race_layer']:.1f}, max ratio {v['max_ratio']:.1f}", flush=True)
res["injected"] = {"n": len(INJECTED), "min": min(INJECTED), "median": sorted(INJECTED)[len(INJECTED) // 2], "max": max(INJECTED)}
open("/out/r12_chain_rule_calibration.json", "w").write(json.dumps(res, indent=1, default=float))
print("CHAIN_RULE_CALIBRATION done")
