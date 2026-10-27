"""Poison test of the hybrid chain with the cold pair's DFL (review): inter / y NaN-filled before every call, then
split -> board K1 cold (DFL) -> board K2 cold (PDL, DFL poll) -> mkw K1 hot (PDL, exit wait) -> mkw K2 hot (PDL, waits)
-> combine (PDL, resets the counters); output vs the fp32 reference, counters must be 0 after every call.
Env (hooked twin): MOE_REVSLOW=1 slow board K1 (DFL builds), MKW_REVSLOW=1 slow mkw K1; MOE_REVNOPOLL=1 negative
control (board K2 skips its poll); MODES=2,2 negative control (mkw kernels launched under PDL without any wait).
usage: python poison_hd.py <hooked.py> <reps> bs:dist:thr,..."""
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
reps = int(sys.argv[2])
W = H.local_weights()
st = m.prepare(W)
assert st.get("kw_occ"), "mkw unavailable"
mode1, mode2 = (int(v) for v in os.environ.get("MODES", "3,1").split(","))
wk = (2, 1, 128, 8, 1)
vh1, vh2 = m._mkw_vid(wk, True), m._mkw_vid(wk, False)
tot = [0, 0, 0]
for item in sys.argv[3].split(","):
    bs, dist, thr = item.split(":")
    bs, thr = int(bs), int(thr)
    b = m._bucket(bs)
    k1, c1, k2, c2, pdl = m.DEFAULTS[b][:5]
    df, fl = m._dfl(pdl), m._dff(pdl)
    assert df, f"bucket {b} has no DF"
    v1 = m._vid(*k1[:5], 1, 0, *k1[5:])
    v2 = m._vid(*k2[:5], 0, 0, *k2[5:])
    nbad = nrdy = 0
    for r in range(reps):
        d = make_input(bs, dist, 4040 + 37 * r + bs)
        ids, x, tw = d["topk_ids"].contiguous(), d["hidden_states"].contiguous(), d["topk_weights"].contiguous()
        inter = torch.full((bs * 8, m.HD), float("nan"), dtype=torch.bfloat16, device="cuda")
        y = torch.full((bs * 8, m.HD), float("nan"), dtype=torch.float32, device="cuda")
        out = torch.empty((bs, m.HD), dtype=torch.bfloat16, device="cuda")
        ids_cold = torch.empty_like(ids)
        m._MKW["ext"].mkw_split(ids, 0, 32, thr, ids_cold)
        m._gemm1(st, v1, m._grid(v1, bs, c1), ids_cold, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0, dflow=df, dfl=fl)
        m._gemm2(st, v2, m._grid(v2, bs, c2), ids_cold, inter, y, 0, 32, True, 0, 0, 0, 0, dflow=df, v1=v1)
        m._mkw_gemm(st, vh1, ids, x, inter, 0, 32, True, mode1, hthr=thr)
        m._mkw_gemm(st, vh2, ids, inter, y, 0, 32, False, mode2, hthr=thr)
        m._EXT.combine(ids, tw, y, st["norm_w"], out, 0, 32, True, st["rdy"], 32)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        nbad += not ok
        rz = int(st["rdy"].abs().sum())
        nrdy += rz != 0
        st["rdy"].zero_()
    tot[0] += nbad; tot[1] += reps; tot[2] += nrdy
    print(f"bs{bs} {dist} thr{thr} bucket {b} pdl {pdl}: {nbad}/{reps} poisoned, rdy!=0 after {nrdy}", flush=True)
print(f"TOTAL {tot[0]}/{tot[1]} poisoned, rdy!=0 after {tot[2]} (modes {mode1},{mode2}, "
      f"REVSLOW={os.environ.get('MOE_REVSLOW')}, MKW_REVSLOW={os.environ.get('MKW_REVSLOW')}, NOPOLL={os.environ.get('MOE_REVNOPOLL')})", flush=True)
