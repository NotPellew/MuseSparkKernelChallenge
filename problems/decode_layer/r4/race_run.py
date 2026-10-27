"""Minimal driver for compute-sanitizer racecheck: prepare, then eager kernel_fn on a few shapes (SL on)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import local_check as lc
import reference
mod = lc.load_module(sys.argv[1])
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
lc.override_plans(mod, state, sys.argv[3] if len(sys.argv) > 3 else "set:sl=1")
for i, text in enumerate(sys.argv[2].split(";")):
    case = lc.parse_case(text, 77 + i)
    ok, msg = lc.check(mod, state, case, weights)
    print("PASS" if ok else "FAIL", text, msg[:120], flush=True)
