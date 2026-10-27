"""Lean compute-sanitizer driver for r21k zgc on H200.

Skips unrelated mkw/wsk engines and zgc's own prepare sweep. SAN_NOREF=1 avoids additional
fp32-reference allocations after prepare. SAN_BS overrides 1,8,16,33,64.
"""
import os
import sys
import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402

mod = H.load_module(sys.argv[1])
mod.VERBOSE = False
mod.KW_TABLE = {}
mod.WS_TABLE = {}
mod.MKW_ALWAYS_BUILD = False
mod.WS_ALWAYS_BUILD = False
weights = H.local_weights()
st = mod._prepare_zc_r20(weights)
assert st.get("mode") == "fused"
mod._zc_scratch(st, weights["w13"].device)
st["zc"] = {b: True for b in mod.ZC_BUCKETS}
bss = [int(v) for v in os.environ.get("SAN_BS", "1,8,16,33,64").split(",")]
nitems = nbad = nreset = 0
for bs in bss:
    for dist in (("normal", "skewed") if bs in (16, 32, 33, 64) else ("normal",)):
        d = reference.generate_input(bs, "ep8", 99 + bs, dist=dist)
        out = mod._zc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], st, mod._bucket(bs), 0, 32)
        torch.cuda.synchronize()
        if os.environ.get("SAN_NOREF") == "1":
            ok, msg = bool(torch.isfinite(out).all()), "finite only (SAN_NOREF)"
        else:
            ok, msg = reference.check_implementation(d, out, weights)
        reset = (int(st["rdy"].abs().sum()) == 0 and int(st["zc_cnt"].abs().sum()) == 0
                 and int(st["zc_bar"].abs().sum()) == 0)
        if not reset:
            mod._zc_reset(st)
            nreset += 1
        nitems += 1
        nbad += not ok
        print(f"bs{bs} {dist}: ok={ok} msg={str(msg)[:100]} reset={reset}", flush=True)
print(f"SAN_ZGC_SUMMARY items={nitems} wrong={nbad} reset_nonzero={nreset}", flush=True)
