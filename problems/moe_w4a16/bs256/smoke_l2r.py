#!/usr/bin/env python3
"""bs256 lab smoke (H200): reference check of a candidate and hard5 on the WGS shapes, including routings with split
(> 64-token) experts, plus the max |cand - hard5| and each side's job / split counts. Repeated launches per case.
  python3 problems/moe_w4a16/bs256/smoke_l2r.py [cand.py]"""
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


def main():
    cand = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_l2r.py")
    base = load(os.path.join(PROB, "rebase", "cand_vj_hard5.py"), "l2r_base")
    cmod = load(cand, "l2r_cand")
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = base.prepare({k: v.clone() for k, v in weights.items()})
    cstate = cmod.prepare({k: v.clone() for k, v in weights.items()})
    cases = []
    for bs in (32, 33, 64, 128, 192, 256, 257, 300):
        for seed in (1, 2):
            cases.append((f"bs{bs} normal s{seed}", reference.generate_input(bs, "ep8", seed=700 + bs + seed, dist="normal", device="cuda")))
    for bs in (128, 256):
        cases.append((f"bs{bs} skewed", reference.generate_input(bs, "ep8", seed=77 + bs, dist="skewed", device="cuda")))
    bad = 0
    for name, data in cases:
        ids = data["topk_ids"]
        cnt = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
        splits = int(((cnt + 63) // 64 - 1).clamp(min=0).sum())
        res = []
        for mod, st in ((base, state), (cmod, cstate)):
            for _ in range(3):
                out = mod.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            res.append((ok, msg, out.float()))
        d = (res[0][2] - res[1][2]).abs().max().item()
        bad += 0 if (res[0][0] and res[1][0]) else 1
        print(f"{name:22s} experts {int((cnt > 0).sum()):2d} extra-chunks {splits:2d}  base {'OK ' if res[0][0] else 'BAD'} "
              f"cand {'OK ' if res[1][0] else 'BAD'} max|cand-base| {d:.3e}" + ("" if res[0][0] and res[1][0] else f" [{res[0][1]} | {res[1][1]}]"), flush=True)
    print("L2R_SMOKE", "OK" if bad == 0 else f"BAD {bad}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
