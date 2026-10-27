"""H200 measurement: in-layer paired A/B of the o11a lab routes. Every replay is checked.

Not a freeze. Adoption for the score is the judge lab check of cand_o11a_lab_cz.py.
This process skips that lab (O11_SKIP_LAB) and measures the same routes itself.

Per shape: one reference check of the candidate plan, an eager base-vs-candidate check
(same experts, out/stream rel < 1e-2, rdy 0), then 4 rounds x 8 cold-L2 graph replays
of each side. Every replay must match that side's captured output (rel < 1e-3, same ids)
and leave rdy at 0. A route is reported ADOPT only when its ratio (cand/base) is <= 0.97
and, for mkw, both sliding and full are. Printing ADOPT here does not change a file.

usage (repo root, judge image): python3 problems/decode_layer/o14/h200_ab.py
"""
from __future__ import annotations

import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, LAYER)
os.environ["O11_SKIP_LAB"] = "1"

import local_check as lc  # noqa: E402
import reference  # noqa: E402

CAND = os.path.join(HERE, "cand_o11a_lab.py")
ROUNDS = 4
REPS = 8


def capture(mod, state, data, plan):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mod._layer(data, state, plan)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = mod._layer(data, state, plan)
    torch.cuda.synchronize()
    return graph, outs


def time_checked(mod, graph, outs, expect, rdy, flush):
    """Per-round median microseconds, or (None, reason). The events cover only the replay."""
    rounds = []
    worst = 0.0
    for _ in range(ROUNDS):
        samples = []
        for _i in range(REPS):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            torch.cuda.synchronize()
            if rdy is not None and int(rdy.sum()) != 0:
                return None, f"rdy {int(rdy.sum())}"
            eh = mod._rel(outs[0], expect[0])
            es = mod._rel(outs[1], expect[1])
            worst = max(worst, eh, es)
            if eh >= 1e-3 or es >= 1e-3 or not torch.equal(outs[2], expect[2]):
                return None, f"replay h {eh:.2e} s {es:.2e}"
            samples.append(a.elapsed_time(b) * 1e3)
        rounds.append(sorted(samples)[len(samples) // 2])
    return rounds, worst


def measure(mod, state, weights, tag, batch, q_len, layer, seed, bucket, base_plan, cand_plan):
    dev = state["qkv_gate"].device
    text = (f"batch {batch}, ctx 80000, layer {layer}, page 1, q_len {q_len}, dist soft"
            + (", spread agentic" if batch > 1 else ""))
    saved = state["plans"][bucket]
    state["plans"][bucket] = cand_plan
    try:
        ok, msg = lc.check(mod, state, lc.parse_case(text, seed), weights)
    finally:
        state["plans"][bucket] = saved
    if not ok:
        print(f"[o11h] REJECT {tag} reference {msg}", flush=True)
        return None
    rdy = (state.get("ms") or {}).get("rdy")
    data, info = mod._o11_data(state, batch, q_len, layer, dev, seed, base_plan)
    print(f"[o11h] {tag}: B{batch} L{q_len} {layer} {info}", flush=True)
    if rdy is not None:
        rdy.zero_()
    ref = mod._snapshot(data, state, base_plan)
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11h] REJECT {tag} base rdy {int(rdy.sum())}", flush=True)
        return None
    try:
        snap = mod._snapshot(data, state, cand_plan)
    except Exception as e:
        print(f"[o11h] REJECT {tag} eager {type(e).__name__}: {str(e)[:160]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    if rdy is not None and int(rdy.sum()) != 0:
        print(f"[o11h] REJECT {tag} cand rdy {int(rdy.sum())}", flush=True)
        rdy.zero_()
        return None
    agree, _c, amsg = mod._agree(snap, ref)
    same = (snap[2].sort(-1).values == ref[2].sort(-1).values).all(-1)
    e_o = mod._rel(snap[0][same], ref[0][same]) if bool(same.any()) else 1.0
    e_s = mod._rel(snap[1][same], ref[1][same]) if bool(same.any()) else 1.0
    if not (agree and e_o < 1e-2 and e_s < 1e-2 and bool(same.any())):
        print(f"[o11h] REJECT {tag} eager {amsg} out {e_o:.2e} st {e_s:.2e}", flush=True)
        return None
    flush = torch.empty(256 * 2**20 // 4, device=dev)

    def side(plan):
        graph, outs = capture(mod, state, data, plan)
        expect = [t.detach().clone() for t in outs]
        if rdy is not None:
            rdy.zero_()
        try:
            return time_checked(mod, graph, outs, expect, rdy, flush)
        finally:
            del graph

    try:
        tb, wb = side(base_plan)
        tc, wc = side(cand_plan)
    except Exception as e:
        print(f"[o11h] REJECT {tag} graph {type(e).__name__}: {str(e)[:160]}", flush=True)
        torch.cuda.synchronize()
        if rdy is not None:
            rdy.zero_()
        return None
    if tb is None or tc is None:
        print(f"[o11h] REJECT {tag} reps base {wb} cand {wc}", flush=True)
        if rdy is not None:
            rdy.zero_()
        return None
    ratios = [c / b for b, c in zip(tb, tc)]
    ratio = statistics.median(ratios)
    print(f"[o11h] RATIO {tag} {ratio:.4f} base {statistics.median(tb):.1f} "
          f"cand {statistics.median(tc):.1f} eager {e_o:.2e}/{e_s:.2e} "
          f"replay {wb:.2e}/{wc:.2e} reps {ROUNDS * REPS}+{ROUNDS * REPS}", flush=True)
    return ratio


def main():
    mod = lc.load_module(CAND)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"[o11h] prepare {time.time() - t0:.1f}s", flush=True)
    kw = (state.get("ms") or {}).get("kw") or {}
    cfgs = mod._WV9.get("cfgs") or set()
    adopted = []
    P = state["plans"]

    def both_mkw(bucket, batch, q_len, seed):
        if bucket not in kw:
            print(f"[o11h] REJECT mkw{bucket} no kw entry", flush=True)
            return
        ratios = {}
        base = P[bucket]
        cand = dict(base, mkw=1)
        for layer, bit in (("sliding", "s"), ("full", "f")):
            ratios[bit] = measure(
                mod, state, weights, f"T{bucket}{bit} mkw", batch, q_len, layer,
                seed + (bit == "f"), bucket, base, cand)
            torch.cuda.empty_cache()
        if ratios.get("s") is not None and ratios.get("f") is not None and ratios["s"] <= 0.97 and ratios["f"] <= 0.97:
            adopted.append(f"mkw{bucket}")
            print(f"[o11h] ADOPT mkw{bucket} s {ratios['s']:.4f} f {ratios['f']:.4f}", flush=True)
        else:
            print(f"[o11h] REJECT mkw{bucket} s {ratios.get('s')} f {ratios.get('f')}", flush=True)

    def one_wv(tag, bucket, key, var, batch, q_len, layer, seed):
        plan = P[bucket]
        if not plan.get(key) or plan[key][0] != "wv9":
            print(f"[o11h] REJECT {tag} plan has no wv9", flush=True)
            return
        cand = mod._o11_with_var(plan, key, var)
        cfg = cand[key][1][1]
        cid = mod._cid9(cfg)
        if cid not in cfgs:
            print(f"[o11h] REJECT {tag} cfg {cfg} not compiled ({cid})", flush=True)
            return
        ratio = measure(mod, state, weights, tag, batch, q_len, layer, seed, bucket, plan, cand)
        torch.cuda.empty_cache()
        if ratio is not None and ratio <= 0.97:
            adopted.append(tag)
            print(f"[o11h] ADOPT {tag} {ratio:.4f}", flush=True)
        else:
            print(f"[o11h] REJECT {tag} {ratio}", flush=True)

    both_mkw(256, 32, 8, 2101)
    both_mkw(128, 16, 8, 2103)
    one_wv("wv9t128f", 128, "a9_f", 15136, 16, 8, "full", 2201)
    one_wv("wv9t256f", 256, "a9_f", 15136, 32, 8, "full", 2202)
    one_wv("wv9t8f", 8, "a9_f", 14848, 1, 8, "full", 2203)
    one_wv("wv9t256s", 256, "a9_s", 14848, 32, 8, "sliding", 2204)
    names = " ".join(adopted) if adopted else "none"
    print(f"[o11h] ADOPT {names}", flush=True)
    print("[o11h] measurement only; do not freeze from this process", flush=True)


if __name__ == "__main__":
    main()
