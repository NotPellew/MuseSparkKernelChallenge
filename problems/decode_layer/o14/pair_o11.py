"""Local numeric smoke of the o11a plain lab file. Not an adoption.

Sets O11_SKIP_LAB so prepare does not run the paired A/B (local ratios are not a freeze
decision). The mkw self-test still runs, bucket 256 then 128. After prepare, plan 256's
mkw flag is turned on when that bucket self-tested, and the layer is checked against the
reference. T256 sliding and full must take the hybrid. T128, T32 and T8 must stay on the
board MoE path. A direct hybrid call passes k1pdl=True and an after_k1 hook (the scored
plan's pdl flag is false, so the layer path itself passes k1pdl false).

usage (under dev/gpurun, OKC_MEM=12G):
  python o14/pair_o11.py
"""
from __future__ import annotations

import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
os.chdir(LAYER)

os.environ["O11_SKIP_LAB"] = "1"

import local_check as lc  # noqa: E402

CAND = os.path.join(HERE, "cand_o11a_lab.py")

CASES = [
    ("T256s", "batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft", True),
    ("T256f", "batch 32, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft", True),
    ("T128f", "batch 16, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft", False),
    ("T32f", "batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft", False),
    ("T8f", "batch 1, ctx 80000, layer full, page 1, q_len 8, dist soft", False),
]


def main():
    mod = lc.load_module(CAND)
    fails = []
    worst = {}
    orig_self = mod._mkw_selftest_bucket

    def wrapped_self(state, b, kw, occ):
        try:
            err = orig_self(state, b, kw, occ)
        except Exception as e:
            fails.append((b, f"{type(e).__name__}: {e}"))
            raise
        worst[b] = err
        print(f"[pair] self-test bucket {b} worst rel {err:.3e}", flush=True)
        return err

    mod._mkw_selftest_bucket = wrapped_self
    import reference
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"[pair] prepare {time.time() - t0:.1f}s", flush=True)
    if fails:
        for b, msg in fails:
            print(f"FAIL self-test bucket {b}: {msg}", flush=True)
        sys.exit(1)
    ms = state.get("ms") or {}
    kw = ms.get("kw") or {}
    print(f"[pair] kw buckets {sorted(kw)} worst { {b: f'{e:.3e}' for b, e in worst.items()} }", flush=True)
    if 256 not in kw:
        print("FAIL mkw bucket 256 was not installed", flush=True)
        sys.exit(1)
    state["plans"][256]["mkw"] = 1
    state["plans"][128]["mkw"] = 0
    cfgs = mod._WV9.get("cfgs") or set()
    need = {
        "tu": (128, 4, 2, 1, 15136),
        "bn64": (64, 6, 2, 1, 14848),
    }
    for name, cfg in need.items():
        cid = mod._cid9(cfg)
        print(f"[pair] wv9 {name} {cfg} cid {cid} compiled {cid in cfgs}", flush=True)
        if cid not in cfgs:
            print(f"FAIL wv9 config {name} was not compiled", flush=True)
            sys.exit(1)

    n_hyb = [0]
    n_board = [0]
    seen = []
    orig_fused = mod._ms_kw_fused
    orig_moe = mod._ms_moe

    def wrap_fused(*a, **k):
        n_hyb[0] += 1
        after = a[7] if len(a) >= 8 else k.get("after_k1")
        k1pdl = a[8] if len(a) >= 9 else k.get("k1pdl")
        seen.append((after is not None, bool(k1pdl)))
        return orig_fused(*a, **k)

    def wrap_moe(*a, **k):
        n_board[0] += 1
        return orig_moe(*a, **k)

    mod._ms_kw_fused = wrap_fused
    mod._ms_moe = wrap_moe

    ok_all = True
    for i, (tag, text, want_hyb) in enumerate(CASES):
        n_hyb[0] = 0
        n_board[0] = 0
        seen.clear()
        case = lc.parse_case(text, 11000 + i)
        t1 = time.time()
        ok, msg = lc.check(mod, state, case, weights)
        gok, gmsg, _ = lc.graph_check(mod, state, case, weights)
        rdy = int(state["ms"]["rdy"].abs().sum()) if state.get("ms") is not None else -1
        route_ok = (n_hyb[0] > 0) if want_hyb else (n_hyb[0] == 0 and n_board[0] > 0)
        good = ok and gok and rdy == 0 and route_ok
        ok_all &= good
        print(
            f"{'PASS' if good else 'FAIL'} {tag} [{time.time() - t1:.1f}s] hyb {n_hyb[0]} board {n_board[0]} "
            f"rdy {rdy} k1pdl/hook {seen[:4]} | {msg} | graph {'PASS' if gok else gmsg}",
            flush=True,
        )
        if not good:
            break

    if ok_all:
        st = state["ms"]
        entry = st["kw"][256]
        dev = st["norm_w"].device
        x, lids, tw = mod._mkw_synth(256, 5150, dev)
        hook = {"n": 0}

        def after():
            hook["n"] += 1

        st["rdy"].zero_()
        ref = orig_moe_ref(mod, st, x, lids, tw)
        torch.cuda.synchronize()
        if int(st["rdy"].sum()) != 0:
            print("FAIL board path left rdy nonzero before the direct hybrid call", flush=True)
            sys.exit(1)
        st["rdy"].zero_()
        got = orig_fused(x, lids, tw, st, entry, 0, mod.LOCAL_EXPERTS, after, True)
        torch.cuda.synchronize()
        err = mod._rel(got, ref)
        rdy = int(st["rdy"].sum())
        print(f"[pair] direct k1pdl=True after_k1 hook {hook['n']} rel {err:.3e} rdy {rdy}", flush=True)
        if hook["n"] != 1 or not (err < 1e-2) or rdy != 0 or not bool(torch.isfinite(got).all()):
            print("FAIL direct hybrid call", flush=True)
            sys.exit(1)
        st["rdy"].zero_()
        eager = orig_fused(x, lids, tw, st, entry, 0, mod.LOCAL_EXPERTS, after, True).float()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            orig_fused(x, lids, tw, st, entry, 0, mod.LOCAL_EXPERTS, after, True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = orig_fused(x, lids, tw, st, entry, 0, mod.LOCAL_EXPERTS, after, True)
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        gerr = mod._rel(replay, eager)
        rdy = int(st["rdy"].sum())
        print(f"[pair] direct graph rel {gerr:.3e} rdy {rdy} hook {hook['n']}", flush=True)
        if not (gerr < 1e-3) or rdy != 0:
            print("FAIL direct hybrid graph", flush=True)
            sys.exit(1)
        del graph

    print("ALL OK" if ok_all else "SOME FAILED", flush=True)
    sys.exit(0 if ok_all else 1)


def orig_moe_ref(mod, st, x, lids, tw):
    return mod._ms_fused2(x, lids, tw, st, mod._ms_pick(st, x.shape[0]), 0, mod.LOCAL_EXPERTS)


if __name__ == "__main__":
    main()
