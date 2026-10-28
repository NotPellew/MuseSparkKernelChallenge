#!/usr/bin/env python3
import importlib.util
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference

path = os.path.join(os.path.dirname(__file__), "cand_const_base.py")
spec = importlib.util.spec_from_file_location("moe_constant_phase", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for name in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
    defs = tuple(getattr(mod, name))
    setattr(mod, name, defs + ("-DOKC_DEBUG=1",))
mod.DIAG = False

weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
sfx = state.get("sfx", ())
mod.DIAG_VARIANTS = {
    "main": tuple(mod._main_defines(sfx)) + sfx,
    "tiny": mod.TINY_DEFINES + sfx,
    "tiny2": mod.TINY2_DEFINES + sfx,
    "mid": mod.MID_DEFINES + sfx,
}
mod._diag(state, weights)
print("PHASE_LAB_DONE", flush=True)
