"""One o12b route under compute-sanitizer. Does not edit the frozen file.

Exclusive lane, one route per process. Racecheck is not a mode: 0080/0081 die with the
internal sanitizer error on this file. Caching allocator stays on (the wsk self-test captures
a graph). PREP deadlines are 10000 in this process only. CZ is off.

Contexts stay small. Sliding cases use ctx 4096 so the attended span is the 2048 window,
which is inside A9_TUNED_SPAN and selects the baked route. ctx 600 would miss it
(span/2048 = 0.29). Full wsk uses ctx 512 and every a9 route is cleared, so prepare does
not allocate an 80k cache.

Attention routes replace _wsk_maybe and _mkw_maybe with no-ops before prepare, so the
T256 sweep does not run in those processes.

usage: O12B_ROUTE=wsk|t32s|t256s python3 problems/decode_layer/o15/h200_san_o12b.py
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

CAND = os.environ.get("O12B_CAND") or os.path.join(LAYER, "cand_o12b_frozen.py")
ROUTE = os.environ.get("O12B_ROUTE") or ""

# (case text, plan bucket, what must be true of the attention choice or the wsk plan)
ROUTES = {
    "wsk": (
        "batch 32, ctx 512, layer full, page 1, q_len 8, spread agentic, dist soft",
        256,
        None,
    ),
    "t32s": (
        "batch 32, ctx 4096, layer sliding, page 1, q_len 1, spread agentic, dist soft",
        32,
        ("sl2", (7, 0, 8, 1, 7), 0),
    ),
    "t256s": (
        "batch 32, ctx 4096, layer sliding, page 1, q_len 8, spread agentic, dist soft",
        256,
        ("wv9", (4, (64, 6, 2, 1, 0), "t", "pf"), 0),
    ),
}


def _skip(*_a, **_k):
    print("[o12s] wsk/mkw prepare skipped", flush=True)
    return None


def main():
    if ROUTE not in ROUTES:
        print(f"[o12s] FAIL route {ROUTE!r} is not wsk, t32s, or t256s", flush=True)
        sys.exit(2)
    text, bucket, want = ROUTES[ROUTE]
    mod = lc.load_module(CAND)
    mod.PREP_DEADLINE_S = 10000.0
    mod.PREP_FAILSAFE_S = 10000.0
    mod.CZ_ENABLE = False
    mod.BUCKETS = (bucket,)
    keep = None if ROUTE == "wsk" else (bucket, "a9_s")
    for b, plan in mod.DEFAULT_PLANS.items():
        for key in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb"):
            if (b, key) != keep:
                plan[key] = 0
    if ROUTE != "wsk":
        mod._wsk_maybe = _skip
        mod._mkw_maybe = _skip
    hits = {"n": 0}

    def wrap(real):
        def inner(*a, **k):
            hits["n"] += 1
            return real(*a, **k)
        return inner

    if ROUTE == "wsk":
        mod._ws_fused1 = wrap(mod._ws_fused1)
    elif ROUTE == "t32s":
        mod._run_sl2 = wrap(mod._run_sl2)
    else:
        mod._run_wv9 = wrap(mod._run_wv9)
    print(f"[o12s] route {ROUTE} cand {CAND} deadlines 10000/10000 cz off buckets {(bucket,)}", flush=True)
    weights = lc.reference.generate_weights(lc.reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    plan = state["plans"][bucket]
    print(f"[o12s] mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB "
          f"prepare_hits {hits['n']} plan {mod._fmt_plan(plan)}", flush=True)
    if ROUTE == "wsk":
        ws = (state.get("ms") or {}).get("ws") or {}
        if 256 not in ws or plan.get("wsk") != 1:
            print(f"[o12s] FAIL T256 wsk not installed ws={sorted(ws)} wsk={plan.get('wsk')}", flush=True)
            sys.exit(1)
    elif plan.get("a9_s") != want:
        print(f"[o12s] FAIL a9_s {plan.get('a9_s')} wanted {want}", flush=True)
        sys.exit(1)
    hits["n"] = 0
    case = lc.parse_case(text, 4200)
    probe = lc.make_data(case, weights)
    choice = mod._attn_choice(state, probe["config"], probe["page_table"].shape, plan)
    print(f"[o12s] choice {choice}", flush=True)
    if want is not None and choice != want:
        print(f"[o12s] FAIL choice is not the baked route", flush=True)
        sys.exit(1)
    del probe
    ok, msg = lc.check(mod, state, case, weights)
    eager_hits = hits["n"]
    hits["n"] = 0
    gok, gmsg, _ = lc.graph_check(mod, state, case, weights)
    graph_hits = hits["n"]
    rdy = int(state["ms"]["rdy"].abs().sum()) if state.get("ms") is not None else -1
    good = ok and gok and rdy == 0 and eager_hits >= 1 and graph_hits >= 1
    print(f"[o12s] {'PASS' if good else 'FAIL'} {ROUTE} rdy {rdy} eager_hits {eager_hits} "
          f"graph_hits {graph_hits} | {msg} | graph {'PASS' if gok else gmsg}", flush=True)
    print(f"[o12s] mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    print("[o12s] ALL OK" if good else "[o12s] SOME FAILED", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
