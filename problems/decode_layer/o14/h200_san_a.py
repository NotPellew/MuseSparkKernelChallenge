"""Sanitizer driver for mkw256 and WV9 var 15136. Does not edit the frozen file.

The frozen candidate reads PREP_DEADLINE_S / PREP_FAILSAFE_S as globals and has
no env override. This process sets both to 10000 so a slow sanitizer build
cannot stick LEAN. CZ stays off. Warm buckets are only T1 and T256. Full
synthetic contexts are capped at 512 and sliding at 600, and A9_TUNED_SPAN is
moved to those spans so the short cases still enter WV9.

T256 sliding and T256 full are both forced to the compiled config
(128, 4, 2, 1, 15136) with merge_t. That id is in the sm_90 cubin. The BN64
sliding tuple is not a compiled 15136 id, so it is not used.

usage: python3 problems/decode_layer/o14/h200_san_a.py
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
WV9 = ("wv9", (132, (128, 4, 2, 1, 15136), "t"), 0)
FULL_CTX = 512
SLIDE_CTX = 600
CASES = [
    ("T1s", "batch 1, ctx 128, layer sliding, page 1, q_len 1", False),
    ("T256s", "batch 32, ctx 600, layer sliding, page 1, q_len 8, spread agentic, dist soft", True),
    ("T256f", "batch 32, ctx 512, layer full, page 1, q_len 8, spread agentic, dist soft", True),
]


def main():
    mod = lc.load_module(CAND)
    mod.PREP_DEADLINE_S = 10000.0
    mod.PREP_FAILSAFE_S = 10000.0
    mod.CZ_ENABLE = False
    mod.BUCKETS = (1, 256)
    mod.A9_TUNED_SPAN[True] = float(SLIDE_CTX)
    mod.A9_TUNED_SPAN[False] = float(FULL_CTX)
    plan = mod.DEFAULT_PLANS[256]
    plan["a9_s"] = WV9
    plan["a9_f"] = WV9
    plan["a9_s_fb"] = 0
    plan["a9_f_fb"] = 0
    plan["mkw"] = 1
    for p in mod.DEFAULT_PLANS.values():
        for key in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb"):
            v = p.get(key)
            if v and v[0] == "sl2":
                p[key] = 0
    real_syn = mod._synthetic_input

    def syn(batch, q_len, ctx, layer, dev, seed=0, kv_scale=1.0):
        cap = FULL_CTX if layer == "full" else SLIDE_CTX
        return real_syn(batch, q_len, min(ctx, cap), layer, dev, seed=seed, kv_scale=kv_scale)

    mod._synthetic_input = syn
    real_gate = mod._a9_gate

    def gate(state):
        saved = {b: state["plans"].pop(b) for b in list(state["plans"]) if b != 256}
        try:
            real_gate(state)
        finally:
            state["plans"].update(saved)

    mod._a9_gate = gate
    hits = {"wv9": 0, "mkw": 0, "var": None}
    real_wv9 = mod._run_wv9
    real_mkw = mod._mkw_gemm

    def wrap_wv9(data, qkv, wc, state, pdl):
        hits["wv9"] += 1
        hits["var"] = int(wc[1][4])
        return real_wv9(data, qkv, wc, state, pdl)

    def wrap_mkw(*a, **k):
        hits["mkw"] += 1
        return real_mkw(*a, **k)

    mod._run_wv9 = wrap_wv9
    mod._mkw_gemm = wrap_mkw
    if os.environ.get("O11_SAN_SKIP_LT") == "1":
        def _no_lt(state):
            print("[o11s] lt setup skipped so this tool can reach WV9", flush=True)
        mod._lt_setup = _no_lt
    print("[o11s] sanitizer-only budget 10000/10000, buckets (1, 256), cz off, "
          f"ctx full {FULL_CTX} sliding {SLIDE_CTX}", flush=True)
    print(f"[o11s] caching off {os.environ.get('PYTORCH_NO_CUDA_MEMORY_CACHING', '0')}", flush=True)
    weights = lc.reference.generate_weights(lc.reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    p256 = state["plans"][256]
    p256["a9_s"] = WV9
    p256["a9_f"] = WV9
    p256["a9_s_fb"] = 0
    p256["a9_f_fb"] = 0
    p256["mkw"] = 1
    kw = (state.get("ms") or {}).get("kw") or {}
    cid = mod._cid9(WV9[1][1])
    cfgs = mod._WV9.get("cfgs") or ()
    combined = mod._WV9.get("mod") is not None and mod._WV9.get("mod") is mod._SWV.get("mod")
    print(f"[o11s] cand {CAND}", flush=True)
    print(f"[o11s] lean {bool(mod._BUDGET['lean'])} kw {sorted(kw)} mkw {p256.get('mkw')} "
          f"combined {combined} cid {cid} in_cfgs {cid in cfgs}", flush=True)
    print(f"[o11s] a9_s {p256.get('a9_s')} a9_f {p256.get('a9_f')}", flush=True)
    print(f"[o11s] mem {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated "
          f"prepare_hits wv9 {hits['wv9']} mkw {hits['mkw']} var {hits['var']}", flush=True)
    if mod._BUDGET["lean"] or 256 not in kw or p256.get("mkw") != 1 or not combined or cid not in cfgs:
        print("[o11s] FAIL mkw256 or WV9 15136 did not build", flush=True)
        sys.exit(1)
    ok_all = True
    for i, (tag, text, want) in enumerate(CASES):
        case = lc.parse_case(text, 4200 + i)
        probe = lc.make_data(case, weights)
        choice = mod._attn_choice(state, probe["config"], probe["page_table"].shape, p256 if want else state["plans"][1])
        cfg = probe["config"]
        max_tok = probe["page_table"].shape[1] * cfg["page_size"]
        span = min(max_tok, cfg["window"]) if cfg["window"] else max_tok
        print(f"[o11s] {tag} choice {choice} span {span} window {cfg['window']} page {cfg['page_size']}", flush=True)
        if want:
            good_choice = (choice and choice[0] == "wv9" and int(choice[1][1][4]) == 15136)
            if not good_choice:
                print(f"[o11s] FAIL {tag} did not select WV9 15136", flush=True)
                ok_all = False
                del probe
                continue
        del probe
        hits["wv9"] = hits["mkw"] = 0
        hits["var"] = None
        ok, msg = lc.check(mod, state, case, weights)
        eager_ok = (hits["wv9"] >= 1 and hits["var"] == 15136 and hits["mkw"] >= 1) if want else (
            hits["wv9"] == 0 and hits["mkw"] == 0)
        print(f"[o11s] eager {tag} wv9 {hits['wv9']} var {hits['var']} mkw {hits['mkw']}", flush=True)
        hits["wv9"] = hits["mkw"] = 0
        hits["var"] = None
        gok, gmsg, _ = lc.graph_check(mod, state, case, weights)
        graph_hits = (hits["wv9"] >= 1 and hits["var"] == 15136 and hits["mkw"] >= 1) if want else (
            hits["wv9"] == 0 and hits["mkw"] == 0)
        rdy = int(state["ms"]["rdy"].abs().sum()) if state.get("ms") is not None else -1
        good = ok and gok and rdy == 0 and eager_ok and graph_hits
        ok_all &= good
        print(f"[o11s] {'PASS' if good else 'FAIL'} {tag} rdy {rdy} | {msg} | graph {'PASS' if gok else gmsg} "
              f"| capture wv9 {hits['wv9']} var {hits['var']} mkw {hits['mkw']}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print("[o11s] ALL OK" if ok_all else "[o11s] SOME FAILED", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
