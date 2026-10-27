"""One wg launch for compute-sanitizer: argv = var S stages ev m."""
import sys
import torch
from wg_test import load
mod = load(["base_r3f1.py", "wg.py"], "cand_wgsan1")
mod._WG_SRC = mod._WG_SRC.replace("WG_TIMEOUT = 1ll << 29", "WG_TIMEOUT = 1ll << 42")  # sanitizers run ~1000x slower
assert mod._wg_build() is not None, mod._WG_ERR
var, sp, st, ev, m = map(int, sys.argv[1:6])
gen = torch.Generator(device="cuda").manual_seed(1)
n, k = 2304, 8192
W = (torch.randn((n, k), generator=gen, device="cuda") / k ** 0.5).to(torch.bfloat16)
state = {"qkv_gate": W}
mod._wg_state(state, "cuda")
x = mod._synthetic_x(m, k, gen, "cuda")
o = mod._run(("wg", (var, sp, st, ev)), "qkv_gate", x, n, state)
torch.cuda.synchronize()
ref = x.double() @ W.double().T
print((var, sp, st, ev), m, float((o.double() - ref).norm() / ref.norm()), int(state["wg_err"].max()))
