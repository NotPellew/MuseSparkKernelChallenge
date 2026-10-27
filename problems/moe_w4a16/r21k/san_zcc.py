"""Lean compute-sanitizer driver for r21k cluster K3 (CL2 and CL4)."""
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
st = mod._prepare_zcc_prior(weights)
assert st.get("mode") == "fused"
bss = [int(v) for v in os.environ.get("SAN_BS", "1,8,16,33,64").split(",")]
nitems = nbad = 0
for cl in (2, 4):
    for bs in bss:
        for dist in (("normal", "skewed") if bs in (16, 33, 64) else ("normal",)):
            d = reference.generate_input(bs, "ep8", 199 + bs, dist=dist)
            out = mod._zcc_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], st, mod._bucket(bs), cl, 0, 32)
            torch.cuda.synchronize()
            if os.environ.get("SAN_NOREF") == "1":
                ok, msg = bool(torch.isfinite(out).all()), "finite only (SAN_NOREF)"
            else:
                ok, msg = reference.check_implementation(d, out, weights)
            nitems += 1
            nbad += not ok
            print(f"CL{cl} bs{bs} {dist}: ok={ok} msg={str(msg)[:100]} rdy={int(st['rdy'].abs().sum())}", flush=True)
print(f"SAN_ZCC_SUMMARY items={nitems} wrong={nbad}", flush=True)
