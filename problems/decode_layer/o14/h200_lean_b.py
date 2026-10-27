"""Memcheck the lean board path that 0023 racecheck faulted on.

Sanitizer-only. Does not edit cand_o11a_cz_frozen.py. The frozen file has no
deadline env var; this process sets PREP_DEADLINE_S to 0 so the first mandatory
build sticks LEAN, and keeps PREP_FAILSAFE_S high so warm T1 still runs.
BUCKETS is only (1,), CZ is off. Mandatory board modules still build: ms, lsk,
c1, sl. mkw and WV9 must not.

usage: python3 problems/decode_layer/o14/h200_lean_b.py
"""
from __future__ import annotations

import gc
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)

import local_check as lc  # noqa: E402

CAND = os.environ.get("O11_CAND") or os.path.join(LAYER, "cand_o11a_cz_frozen.py")
CASES = [
    ("T1s", "batch 1, ctx 600, layer sliding, page 1, q_len 1"),
    ("T1f", "batch 1, ctx 600, layer full, page 1, q_len 1"),
]


def main():
    mod = lc.load_module(CAND)
    mod.PREP_DEADLINE_S = 0.0
    mod.PREP_FAILSAFE_S = 10000.0
    mod.CZ_ENABLE = False
    mod.BUCKETS = (1,)
    print("[lean] sanitizer-only lean board path: deadline 0, failsafe 10000, "
          f"buckets {mod.BUCKETS}, cz off, cand {CAND}", flush=True)
    print(f"[lean] caching off {os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING', '0')}", flush=True)
    weights = lc.reference.generate_weights(lc.reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    kw = (state.get("ms") or {}).get("kw") or {}
    built = {n: state.get(n) is not None for n in ("ms", "lsk", "c1", "sl", "wv9", "sl2")}
    print(f"[lean] lean {bool(mod._BUDGET['lean'])} built {built} kw {sorted(kw)}", flush=True)
    print(f"[lean] mem {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated", flush=True)
    if not mod._BUDGET["lean"] or not built["ms"] or not built["lsk"] or not built["c1"] or not built["sl"]:
        print("[lean] FAIL board path did not build under LEAN", flush=True)
        sys.exit(1)
    if built["wv9"] or kw:
        print("[lean] FAIL optional mkw/WV9 built; this is not the lean path", flush=True)
        sys.exit(1)
    ok_all = True
    for i, (tag, text) in enumerate(CASES):
        case = lc.parse_case(text, 4100 + i)
        data = lc.make_data(case, weights)
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = lc.reference.check_implementation(data, lc.reference.collect(data, out), weights)
        rdy = int(state["ms"]["rdy"].abs().sum()) if state.get("ms") is not None else -1
        good = ok and rdy == 0
        ok_all &= good
        print(f"[lean] {'PASS' if good else 'FAIL'} {tag} rdy {rdy} | {msg}", flush=True)
        del data, out
        gc.collect()
        torch.cuda.empty_cache()
    print("[lean] ALL OK" if ok_all else "[lean] SOME FAILED", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
