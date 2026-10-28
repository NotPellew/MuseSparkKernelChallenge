#!/usr/bin/env python3
import importlib.util
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("moe_constant_small_smoke", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from nvfp4 import random_weights

mod.MAIN_DEFINES = ()
gen = torch.Generator(device="cuda").manual_seed(reference.WEIGHTS_SEED)
w13, w13_sf, gs13 = random_weights(2 * reference.D_EXPERT, reference.D_HIDDEN, generator=gen, device="cuda", leading=(32,))
w2, w2_sf, gs2 = random_weights(reference.D_HIDDEN, reference.D_EXPERT, generator=gen, device="cuda", leading=(32,))
weights = {
    "w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.expand(32).contiguous(),
    "w2": w2, "w2_sf": w2_sf, "w2_gs": gs2.expand(32).contiguous(),
    "post_norm_w": (0.1 * torch.randn((reference.D_HIDDEN,), generator=gen, device="cuda")).to(torch.bfloat16),
}
state = mod.prepare({k: v.clone() for k, v in weights.items()})
for bs, dist, seed in ((1, "normal", 4243), (1, "skewed", 71), (4, "normal", 19), (8, "normal", 4250), (8, "skewed", 17), (16, "normal", 4258)):
    data = reference.generate_input(bs, "ep8", seed=seed, dist=dist, device="cuda")
    out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, out, weights)
    print(f"SMALL_SMOKE bs={bs} dist={dist} ok={ok} {str(msg).split(chr(10))[0]}", flush=True)
    if not ok:
        raise SystemExit(1)
print("SMALL_SMOKE_OK", flush=True)
