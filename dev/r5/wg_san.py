"""Small wg run for compute-sanitizer (emulation path on sm_120)."""
import sys
import torch
from wg_test import load
mod = load(["base_r3f1.py", "wg.py"], "cand_wgsan")
assert mod._wg_build() is not None, mod._WG_ERR
gen = torch.Generator(device="cuda").manual_seed(1)
n, k = 2304, 8192
W = (torch.randn((n, k), generator=gen, device="cuda") / k ** 0.5).to(torch.bfloat16)
state = {"qkv_gate": W}
mod._wg_state(state, "cuda")
for cfg, m in (((0, 3, 3, 20), 128), ((2, 3, 2, 3), 130), ((4, 1, 2, 0), 200), ((1, 7, 2, 1), 100), ((18, 3, 3, 20), 128)):
    x = mod._synthetic_x(m, k, gen, "cuda")
    for _ in range(2):
        o = mod._run(("wg", cfg), "qkv_gate", x, n, state)
    torch.cuda.synchronize()
    ref = x.double() @ W.double().T
    print(cfg, m, float((o.double() - ref).norm() / ref.norm()), int(state["wg_err"].max()))
