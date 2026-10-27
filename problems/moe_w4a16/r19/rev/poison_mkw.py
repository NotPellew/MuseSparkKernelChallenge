"""PDL ordering test of the mkw K1 -> K2 edge (review): inter and y filled with NaN before every call, K1 = mkw (hooked
copy, MKW_REVSLOW=1 makes every 5th K1 CTA sleep before each task so early K2 CTAs would read poison), K2 = mkw with
pdl 1 (griddepcontrol.wait before the first inter load: expect 0 poisoned) or pdl 2 (negative control: PDL launch, no
wait: expect poisoned / wrong outputs), K3 = combine; output checked against the fp32 reference.
usage: MKW_REVSLOW=1 python poison_mkw.py <hooked.py> <reps> bs:dist,... [k1key k2key]"""
import os, sys
import torch
PROB = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16"
sys.path.insert(0, PROB)
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/rev")
import harness_local as H
import reference
from routings import make_input
m = H.load_module(sys.argv[1])
m.VERBOSE = False
if hasattr(m, "LAB_SIZES"):
    m.LAB_SIZES = ()   # lab files: no in-prepare A/B here
m.MKW_ALWAYS_BUILD = True
reps = int(sys.argv[2])
W = H.local_weights()
st = m.prepare(W)
m._mkw_prepare(st, W, table={})
assert st.get("kw_occ"), "mkw unavailable"
keys = [eval(k) for k in sys.argv[4:6]] if len(sys.argv) > 5 else [(2, 1, 64, 8, 1), (2, 1, 64, 8, 1)]
v1, v2 = m._mkw_vid(keys[0], True), m._mkw_vid(keys[1], False)
tot = {1: [0, 0], 2: [0, 0]}
for item in sys.argv[3].split(","):
    bs, dist = item.split(":")
    bs = int(bs)
    for mode in (1, 2):
        nbad = 0
        for r in range(reps):
            d = make_input(bs, dist, 31337 + 101 * r + bs)
            ids, x, tw = d["topk_ids"].contiguous(), d["hidden_states"].contiguous(), d["topk_weights"].contiguous()
            inter = torch.full((bs * 8, m.HD), float("nan"), dtype=torch.bfloat16, device="cuda")
            y = torch.full((bs * 8, m.HD), float("nan"), dtype=torch.float32, device="cuda")
            out = torch.empty((bs, m.HD), dtype=torch.bfloat16, device="cuda")
            m._mkw_gemm(st, v1, ids, x, inter, 0, 32, True, 0)
            m._mkw_gemm(st, v2, ids, inter, y, 0, 32, False, mode)
            m._EXT.combine(ids, tw, y, st["norm_w"], out, 0, 32, True, st["rdy"], 0)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, W)
            nbad += not ok
        tot[mode][0] += nbad
        tot[mode][1] += reps
        print(f"bs{bs} {dist} K2 pdl={mode}{' (NEGATIVE CONTROL: no wait)' if mode == 2 else ''}: {nbad}/{reps} poisoned", flush=True)
print(f"pdl1 (real) {tot[1][0]}/{tot[1][1]} poisoned; pdl2 (control) {tot[2][0]}/{tot[2][1]} poisoned", flush=True)
