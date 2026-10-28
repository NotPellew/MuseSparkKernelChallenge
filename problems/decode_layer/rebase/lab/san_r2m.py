"""compute-sanitizer driver for np2g's R2M (routing in the MoE prologue + the pooler epilogue): the candidate's own
prepare(), then its R2M self-check forced once more (prepare's time-budgeted checks may skip it when the sanitizer
slows everything down): _after_attention with R2M off vs on at T 1, 3, 8, 12, 16, 24, 32 and local_start 0 / 96.
usage: compute-sanitizer --tool racecheck --kernel-name regex=moe_fused python3 .../lab/san_r2m.py <cand_vj_np2g.py>"""
import os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

mod = lc.load_module(sys.argv[1])
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = mod.prepare({k: v.clone() for k, v in W.items()})
torch.cuda.synchronize()
mod._np2g_check(st)
torch.cuda.synchronize()
print("SAN R2M DONE", "R2M ON" if st.get("np2g_ok") else "R2M OFF (check failed or skipped)", flush=True)
