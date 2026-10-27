"""H200 sanitizer driver for the frozen o11a routes. Short context, real kernels.

Loads cand_o11a_cz_frozen.py (override with O11_CAND). That file already selects
mkw at bucket 256 and WV9 var 15136 on T256 full. This driver does not turn on a
rejected route (mkw128, WV9 15136 at T128, WV9 14848). One T256 full case sets
k1pdl=1; the shipped bucket-256 plan leaves k1pdl at 0.

Each case: reference check, one graph replay, rdy == 0. Exit 1 on a numeric or
rdy failure. compute-sanitizer wraps this process.

usage: python3 problems/decode_layer/o14/h200_routes.py
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
os.environ["O11_SKIP_LAB"] = "1"

import local_check as lc  # noqa: E402
import reference  # noqa: E402

CAND = os.environ.get("O11_CAND") or os.path.join(LAYER, "cand_o11a_cz_frozen.py")

# ctx 3000 keeps the sanitizer on the ported kernels without an 80k-token KV walk.
# T256 is the only bucket the frozen file sends through mkw. T256 full is the only
# shape whose WV9 config changed (var 15136).
CASES = [
    ("T256f-k1pdl", "batch 32, ctx 3000, layer full, page 1, q_len 8, spread agentic, dist soft", 256, 1),
    ("T256f", "batch 32, ctx 3000, layer full, page 1, q_len 8, spread agentic, dist soft", 256, None),
    ("T256s", "batch 32, ctx 3000, layer sliding, page 1, q_len 8, spread agentic, dist soft", 256, None),
]


def main():
    mod = lc.load_module(CAND)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    kw = (state.get("ms") or {}).get("kw") or {}
    p256, p128 = state["plans"][256], state["plans"][128]
    var256 = p256.get("a9_f", (None, (None, (0,))))[1][1][4]
    var128 = p128.get("a9_f", (None, (None, (0,))))[1][1][4]
    print(f"[o11s] cand {CAND}", flush=True)
    print(f"[o11s] kw {sorted(kw)} mkw256 {p256.get('mkw')} T256f {var256} "
          f"mkw128 {p128.get('mkw')} T128f {var128} k1p {p256.get('k1pdl')}", flush=True)
    if 256 not in kw or p256.get("mkw") != 1 or var256 != 15136 or p128.get("mkw") or var128 != 32:
        print("[o11s] FAIL frozen route bake is not mkw256 + WV9 15136 on T256f only", flush=True)
        sys.exit(1)
    ok_all = True
    for i, (tag, text, bucket, k1) in enumerate(CASES):
        saved = state["plans"][bucket].get("k1pdl")
        if k1 is not None:
            state["plans"][bucket]["k1pdl"] = k1
        case = lc.parse_case(text, 3300 + i)
        try:
            ok, msg = lc.check(mod, state, case, weights)
            gok, gmsg, _ = lc.graph_check(mod, state, case, weights)
        finally:
            state["plans"][bucket]["k1pdl"] = saved
        rdy = int(state["ms"]["rdy"].abs().sum()) if state.get("ms") is not None else -1
        good = ok and gok and rdy == 0
        ok_all &= good
        print(f"[o11s] {'PASS' if good else 'FAIL'} {tag} rdy {rdy} | {msg} | graph {'PASS' if gok else gmsg}",
              flush=True)
    print("[o11s] ALL OK" if ok_all else "[o11s] SOME FAILED", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
