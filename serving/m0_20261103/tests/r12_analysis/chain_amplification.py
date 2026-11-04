#!/usr/bin/env python3
"""Round 12, item 1(b): does the startup stage's 60-layer chain amplify M0c's MEASURED T8 nondeterminism (synced
spread 1.32e-4, H200 soak) into the observed 0.55? The M0c module's own FP64 oracle (`_reference`, stock-scale
semantics) stands in for the kernel: deterministic, so every divergence below is the injected perturbation's.
Run in the judge image (tests/r12_analysis/chain_amplification.sh; sm_120, FP64 oracle).

Chains (the startup stage's weights, offsets and routing: layer i = OFFSETS[i % 8], ids shifted by the offset):
  raw        y_{i+1} = MoE_i(y_i)                                 (m0_box.py stage_startup, round 11)
  residual   h_{i+1} = h_i + MoE_i(RMSNorm(h_i)), residual BF16    (the model's MoE block structure: pre-norm,
                                                                    MoE with its post-expert norm, residual add)
Perturbations of layer 1's output, scaled to the MEASURED T8 synced spread 1.32e-4 rel L2:
  flip       +-1 BF16 ulp on a random subset of elements (the kernel's nondeterminism shape: order-dependent FP32
             sums that round to a neighbouring BF16)
  gauss      relative Gaussian noise, rounded to BF16
and, as the chain's A/A estimate, an independent 1.32e-4 flip pattern on EVERY layer's output (a nondeterministic
kernel contributes at every layer).
"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/work/serving/m0_20261103/box")
import m0_box as B  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
TARGET = 1.32e-4                      # MEASURED: H200 soak, default config, T8 synced spread
L = 60
mod = B.load_variant("m0c", stub=False)
w = B.layer_weights("board")
norm = B.make_norm(w["post_norm_w"])
eff = 1.0 + mod._kernel_norm_weight(norm).float()
layers = {lo: B.make_layer(w, lo, norm) for lo in B.OFFSETS}
gs = {lo: (mod._stock_gate_global_scale(lay.gate_up_proj_weight_scale_2), mod._stock_down_global_scale(lay.down_proj_weight_scale_2))
      for lo, lay in layers.items()}


def moe(i, x, ids, tw):
    lo = B.OFFSETS[i % 8]
    return mod._reference(layers[lo], x, (ids + lo) % B.N_GLOBAL, tw, gs[lo][0], gs[lo][1], eff, lo)


def rel(a, b):
    return B.rel(a, b)


def flip(y, p, gen):
    """+-1 BF16 ulp on a random fraction p of the elements (nonzero ones), bit-pattern arithmetic."""
    bits = y.view(torch.int16).clone()
    m = (torch.rand(y.shape, generator=gen, device=y.device) < p) & (y != 0)
    step = torch.where(torch.rand(y.shape, generator=gen, device=y.device) < 0.5, -1, 1).to(torch.int16)
    bits = torch.where(m, bits + step, bits)
    return bits.view(torch.bfloat16)


def flip_to(y, target, gen):
    """A flip pattern whose rel L2 is about `target`. Round 13 correction (Sol R12-S2): the round-12 version re-seeded a
    private generator from gen.initial_seed() and p, so it never advanced the caller's generator (every layer of one
    replay drew the SAME pattern: correlated, not independent, perturbations) and drew a new pattern per bisection step
    (the realized error was not monotone in p and could miss the target). Now ONE uniform mask draw and ONE direction
    draw per call, taken from (and advancing) the caller's generator; the bisection only moves the inclusion threshold
    p (the flipped sets are nested, so the realized error is monotone in p); the closest realization is returned with
    its achieved rel L2. The round-12 receipts (tests/out/r12_chain_*.{json,log}) were made with the old helper and are
    kept as they are: a correlated-perturbation example (not re-run: since round 13 rules A / B are reported only)."""
    u = torch.rand(y.shape, generator=gen, device=y.device)
    step = torch.where(torch.rand(y.shape, generator=gen, device=y.device) < 0.5, -1, 1).to(torch.int16)
    bits = y.view(torch.int16)
    nz = y != 0
    lo, hi = 0.0, 0.2
    best = None
    for _ in range(24):
        p = (lo + hi) / 2
        z = torch.where((u < p) & nz, bits + step, bits).view(torch.bfloat16)
        r = rel(z, y)
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (z, r, p)
        if r < target:
            lo = p
        else:
            hi = p
    return best


def gauss_to(y, target, gen):
    n = torch.randn(y.shape, generator=gen, device=y.device, dtype=torch.float64)
    z = (y.double() * (1 + target * n)).to(torch.bfloat16)
    return z, rel(z, y), None


def rmsnorm(h, eps=1e-6):
    hf = h.float()
    return (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)


def run(kind, t, ids, tw, x0, perturb=None, every=False, seed=0):
    """Per-layer states; perturb(y, gen) -> (y', rel, p) applied to layer 1's MoE output (every: to every layer's)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ys, hs, injected = [], [], []
    y, h = x0, x0
    for i in range(L):
        inp = y if kind == "raw" else rmsnorm(h)
        out = moe(i, inp, ids, tw)
        if perturb is not None and (every or i == 0):
            out, r, _ = perturb(out, gen)
            injected.append(r)
        if kind == "raw":
            y = out
            ys.append(y)
        else:
            h = (h.float() + out.float()).to(torch.bfloat16)
            ys.append(out)
            hs.append(h)
    return ys, hs, injected


def profile(base, pert):
    return [rel(p, b) for p, b in zip(pert, base)]


def summarize(d):
    """final, first layer above 1e-2 / 1e-1, geometric-mean per-layer gain while below 1e-2 (pre-saturation)."""
    first = lambda thr: next((i + 1 for i, v in enumerate(d) if v > thr), None)
    k = first(1e-2) or len(d)
    gains = [d[i] / d[i - 1] for i in range(1, k) if d[i - 1] > 0]
    gm = math.exp(sum(math.log(g) for g in gains) / len(gains)) if gains else None
    return {"final": d[-1], "max": max(d), "first_above_1e-2": first(1e-2), "first_above_1e-1": first(1e-1),
            "gain_geomean_pre_saturation": gm, "layers_used_for_gain": len(gains)}


def main():
    res = {"target": TARGET, "layers": L, "T": {}}
    for t in (8, 256):
        one_T(res, t)
    open("/out/r12_chain_amplification.json", "w").write(json.dumps(res, indent=1, default=float))
    print("CHAIN_AMPLIFICATION done")


def one_T(res, t):
    t0 = time.time()
    x0, ids, tw = B.serving_input(t, 0, 600 + t)   # the startup stage's chain input
    rec = {}
    for kind in ("raw", "residual"):
        base_y, base_h, _ = run(kind, t, ids, tw, x0)
        rec[kind] = {"state_rms": [float(v.float().pow(2).mean().sqrt()) for v in (base_y if kind == "raw" else base_h)][::6]}
        for pname, pfn in (("flip", flip_to), ("gauss", gauss_to)):
            trials = []
            for seed in range(3 if t == 8 else 2):
                y, h, inj = run(kind, t, ids, tw, x0, perturb=lambda z, g: pfn(z, TARGET, g), seed=seed + 1)
                dy = profile(base_y, y)
                dh = profile(base_h, h) if kind == "residual" else None
                trials.append({"injected": inj[0], "y": summarize(dy), "y_profile": dy[::3],
                               **({"h": summarize(dh), "h_profile": dh[::3]} if dh else {})})
            rec[kind][pname] = trials
        # every layer nondeterministic: the chain's own A/A spread estimate
        aa = []
        for seed in range(2):
            y, h, inj = run(kind, t, ids, tw, x0, perturb=lambda z, g: flip_to(z, TARGET, g), every=True, seed=100 + seed)
            aa.append({"y_final": rel(y[-1], base_y[-1]), **({"h_final": rel(h[-1], base_h[-1])} if kind == "residual" else {}),
                       "injected_median": sorted(inj)[len(inj) // 2]})
        rec[kind]["every_layer_flip_aa"] = aa
        s = rec[kind]["flip"][0]
        print(f"T{t} {kind:8}: layer-1 flip {s['injected']:.2e} -> final y {s['y']['final']:.3e} (gain/layer "
              f"{s['y']['gain_geomean_pre_saturation']}, >1e-2 at layer {s['y']['first_above_1e-2']}, >1e-1 at "
              f"{s['y']['first_above_1e-1']})" + (f", final h {s['h']['final']:.3e}" if kind == "residual" else "")
              + f" | every-layer flips: final y {[round(a['y_final'], 5) for a in aa]}"
              + (f", h {[round(a['h_final'], 6) for a in aa]}" if kind == "residual" else ""), flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    res["T"][t] = rec


if __name__ == "__main__":
    main()
