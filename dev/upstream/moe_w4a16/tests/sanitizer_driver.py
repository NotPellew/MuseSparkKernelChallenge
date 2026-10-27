"""compute-sanitizer driver: the package built as in production, then one eager call per listed shape (and the counter check).
usage: python sanitizer_driver.py bs[:dist][,bs[:dist]...] [--a4]     (--a4: the dequant-once a4 pair forced onto sizes where it fits sm_120)
Build flags can be extended with MUSE_MOE_NVCC_FLAGS (the racecheck positive control uses -DMOE_TEST_NO_XRING_BARRIER)."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import torch

import common as C
from muse_moe import MuseMoE, build, dispatch

w = C.local_weights()
moe = MuseMoE(C.moe_weights(w))
assert moe.ext is not None, build.info()
if "--a4" in sys.argv:
    base = moe.plan
    moe.plan = lambda b: dispatch.TABLE[256] if b <= 34 else base(b)
print("build:", build.info(), flush=True)
for item in sys.argv[1].split(","):
    bs, dist = (item.split(":") + ["normal"])[:2]
    bs = int(bs)
    d = C.make_input(bs, dist, 99 + bs)
    out = moe(d["hidden_states"], d["topk_ids"], d["topk_weights"])
    torch.cuda.synchronize()
    e = moe.plan(min(bs, dispatch.BS_CHUNK))
    print(f"bs {bs} {dist} {e.k1}+{e.k2} FL{e.dfl}  finite={bool(torch.isfinite(out.float()).all())}  rdy={int(moe.ws.rdy.abs().sum())}", flush=True)
