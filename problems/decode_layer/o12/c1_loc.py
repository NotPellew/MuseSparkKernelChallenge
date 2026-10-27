"""Localize C1's deviation from its exact emulation: per request (token) rel error of the gated attention output
vs the c1emu emulation, with the request's length, its split count and C1's launch config.
usage: python c1_loc.py <cand.py> "<case>" <seed>"""
import sys

import torch

sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/o12")
sys.argv, _argv = sys.argv[:1] + [sys.argv[1], sys.argv[2], "0", "0", "/dev/null"], sys.argv
import route_num as rn  # noqa: E402  (prepares the module; runs 0 seeds)

R, lc, mod, state, weights = rn.R, rn.lc, rn.mod, rn.state, rn.weights
case = lc.parse_case(_argv[2], int(_argv[3]))
data = lc.make_data(case, weights)
T = data["config"]["tokens"]
plan = mod._plan_for(state, T)
cc = mod._attn_choice(state, data["config"], data["page_table"].shape, plan)
print("choice", cc, "pt", tuple(data["page_table"].shape))
state["dbg"] = {}
mod._layer(data, state, plan)
torch.cuda.synchronize()
dbg = state.pop("dbg")
attn = dbg["attn"].float().view(T, R.Q_SIZE)
loc = data["cache_loc"]
kn = data["k_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
vn = data["v_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
qkvb = (data["attn_input"].float() @ rn.W["qkv_gate"].T).to(torch.bfloat16).float()
emu = rn.emu_attn(data, qkvb, "e4", knew=kn, vnew=vn, p16=True, obf=True)
err = ((attn - emu).view(T, 16, 64).norm(dim=-1) / emu.view(T, 16, 64).norm(dim=-1))
chunk = cc[1][0] if cc[0] == "c1" else None
for b in range(T):
    s = int(data["seq_lens"][b])
    print(f"b {b:2d} seq {s:6d} nsplit {-(-s // chunk) if chunk else '-':>3} err max/head {err[b].max():.2e} "
          f"mean {err[b].mean():.2e}")
