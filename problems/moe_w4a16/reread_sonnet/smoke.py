#!/usr/bin/env python3
"""RR smoke (H200, sm_90 wgmma needed): reference check of c1b and the RR candidate on the WGS shapes, including routings
with several split (> 64-token) experts and 3..6-chunk experts, plus max |cand - c1b| and each case's split counts.
Three launches per case (the fixup / counter state must stay clean). Exit 0 only if every case passes on both sides.
  python3 problems/moe_w4a16/reread_sonnet/smoke.py [cand.py]"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import reference  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hot_case(bs, seed, strength):
    """all 8 routed experts local (0..31), a few very hot ones: 3..6-chunk experts"""
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed + 9)
    heat = torch.rand((32,), generator=g, device="cuda").pow(3) * strength
    sc = torch.rand((bs, 32), generator=g, device="cuda") + heat
    top = sc.topk(8, dim=-1)
    d["topk_ids"] = top.indices.to(torch.int32)
    d["topk_weights"] = (top.values / top.values.sum(-1, keepdim=True)).float()
    return d


def main():
    cand = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_reread_sonnet.py")
    base = load(os.path.join(PROB, "unitready", "cand_push_c1b.py"), "rr_base")
    cmod = load(cand, "rr_cand")
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = base.prepare({k: v.clone() for k, v in weights.items()})
    cstate = cmod.prepare({k: v.clone() for k, v in weights.items()})
    cases = []
    for bs in (32, 33, 64, 128, 192, 256, 257, 300, 384):
        for seed in (1, 2):
            cases.append((f"bs{bs} normal s{seed}", reference.generate_input(bs, "ep8", seed=700 + bs + seed, dist="normal", device="cuda")))
    for bs in (128, 256, 300):
        cases.append((f"bs{bs} skewed", reference.generate_input(bs, "ep8", seed=77 + bs, dist="skewed", device="cuda")))
    for bs, st in ((128, 2.0), (192, 3.0), (256, 2.0), (256, 4.0), (300, 3.0), (384, 4.0), (384, 8.0), (257, 5.0)):
        cases.append((f"bs{bs} hot{st:g}", hot_case(bs, 1000 + bs, st)))
    bad = 0
    for name, data in cases:
        ids = data["topk_ids"]
        cnt = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
        extra = int(((cnt + 63) // 64 - 1).clamp(min=0).sum())
        res = []
        for mod, st in ((base, state), (cmod, cstate)):
            for _ in range(3):
                out = mod.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            res.append((ok, msg, out.float()))
        dmax = (res[0][2] - res[1][2]).abs().max().item()
        good = res[0][0] and res[1][0]
        bad += 0 if good else 1
        print(f"{name:20s} experts {int((cnt > 0).sum()):2d} extra-chunks {extra:2d} max-chunks {int(((cnt.max() + 63) // 64)):d}  c1b {'OK ' if res[0][0] else 'BAD'} "
              f"cand {'OK ' if res[1][0] else 'BAD'} max|cand-c1b| {dmax:.3e}" + ("" if good else f" [{res[0][1]} | {res[1][1]}]"), flush=True)
    print("RR_SMOKE", "OK" if bad == 0 else f"BAD {bad}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
