"""compute-sanitizer driver (review): the candidate's state built exactly as prepare() builds it, minus the self-tests and
graph validation (so the sanitizer sees only the calls below), then one eager kernel_fn per bs (+ the counters check).
usage: python san_rev.py <cand.py> bs[:dist],..."""
import os, sys, math
import torch
PROB = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, PROB)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_local as H
from routings import make_input

m = H.load_module(sys.argv[1])
m.VERBOSE = False
weights = H.local_weights()
dev = weights["w13"].device
state = {"weights": weights, "mode": "torch", "table": {}}
state["norm_w"] = weights["post_norm_w"].to(torch.bfloat16).contiguous()
state["zrow"] = torch.zeros(m.HD, dtype=torch.bfloat16, device=dev)
state["bar"] = torch.zeros(2, dtype=torch.int32, device=dev)
state["rdy"] = torch.zeros(32, dtype=torch.int32, device=dev)
m._build_ext(); m._num_sms(); m._init_occupancy(); m._init_mega_occupancy()
state.update(m._repack(weights, m.LOCAL0, m.NLOCAL))
assert not any(m._is_il(i) or m._is_il2(i) for i in range(len(m.VARIANTS)))
state["sfgen_ids"] = (m._vid(8, 2, 1, 2, 2, 1, 1, 0), m._vid(8, 2, 1, 2, 2 + 256 * m.XLD2, 0, 1, 0))
state["fallback3"] = (m._vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, m._vid(8, 4, 1, 1, 1 + 256 * m.XLD2, 0, 0, 0, 3), 3, 1) + m.KNOBS0
def _entry(k1, c1, k2, c2, pdl, *kn):
    kn = tuple(kn) + m.KNOBS0[len(kn):]
    return (m._vid(*k1[:5], 1, 0, *k1[5:]), c1, m._vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:m.NKN]
state["table"] = {b: _entry(*v) for b, v in m.DEFAULTS.items()}
state["table_board"] = {b: _entry(*v) for b, v in m.DEFAULTS_BOARD.items()}
state["mega_ok"] = False
state["fz_ok"] = False
state["mode"] = "fused"
print("state ready, sf_fast", state["sf_fast"], flush=True)
for item in sys.argv[2].split(","):
    bs, dist = (item.split(":") + ["normal"])[:2]
    bs = int(bs)
    d = make_input(bs, dist, 99 + bs)
    out = m.kernel_fn(d, state)
    torch.cuda.synchronize()
    b = min(m.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    ch = state["table"][b]
    smem_fb = not (m._smem_ok(ch[0], bs) and m._smem_ok(ch[2], bs))
    print(f"bs{bs} {dist} bucket {b} pdl={ch[4]} K1 {m._fmt_v(ch[0])}{' (smem -> fallback3 here)' if smem_fb else ''} "
          f"finite={bool(torch.isfinite(out.float()).all())} rdy={int(state['rdy'].abs().sum())}", flush=True)
