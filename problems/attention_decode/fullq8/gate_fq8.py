#!/usr/bin/env python3
"""Correctness gates for a fullq8 candidate (no timing). Adapted from ../sliding/gate.py.

  reference  every judge test + scored + nearby shape (harness + FULL8_NEARBY): eager reference check, then a
             captured graph replayed 5x and checked again
  soak       >= 2000 graph replays per full q_len 8 scored shape (+ one nearby) with the qkv CHANGING every replay
             (4 states); every replay is compared with that state's base-file (hard3) output (row relative L2 <=
             0.3 %: the float-atomic merges are not bitwise deterministic) and new cache rows bit-exact; each state
             passes the reference before and after
  san        short launches for compute-sanitizer: several tiles per CTA, so the cross-tile wgmma path runs
usage: gate_fq8.py CAND --mode reference|soak|san [--reps 2000]
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import torch  # noqa: E402
import harness_ad as H  # noqa: E402
import reference  # noqa: E402
from ab_fq8 import BASE, FULL8_NEARBY, FULL8_SCORED  # noqa: E402

SAN = [
    "batch 16, ctx 4096, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent",
    "batch 32, ctx 2048, heads tp8, layer full, page 1, q_len 8, dist edges",
    "batch 4, ctx 20000, heads tp8, layer full, page 64, q_len 8, dist soft, kv_scale 0.015625",
    "batch 3, ctx 9000, heads dp, layer full, page 1, q_len 8, dist coherent",
]


def checked(mod, data, label):
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out))
    print("REF", label, ok, msg[:160], flush=True)
    if not ok:
        raise RuntimeError(msg)
    return out


def graph_of(mod, data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data)
    return g, out


def soak(mod, base, shape, reps):
    data = reference.generate_input(seed=7301, **H.parse(shape))
    gen = torch.Generator(device="cuda").manual_seed(1849)
    states = [data["qkv"].clone()]
    for _ in range(3):
        states.append(torch.randn(data["qkv"].shape, device="cuda", generator=gen, dtype=torch.float32).to(torch.bfloat16))
    cols = data["config"]["num_kv_heads"] * 64
    loc = data["cache_loc"].long()
    kv = lambda name: data[name].view(torch.uint8).reshape(-1, cols).index_select(0, loc).clone()  # noqa: E731
    wants, wk, wv = [], [], []
    for i, qkv in enumerate(states):
        data["qkv"].copy_(qkv)
        wants.append(checked(base, data, f"base state{i} {shape}").clone())
        wk.append(kv("k_cache"))
        wv.append(kv("v_cache"))
    graph, out = graph_of(mod, data)
    fails = torch.zeros((), device="cuda", dtype=torch.int32)
    peak = torch.zeros((), device="cuda", dtype=torch.float32)
    for i in range(reps):
        k = i % 4
        data["qkv"].copy_(states[k])
        graph.replay()
        f, w = out.float(), wants[k].float()
        den = w.square().mean(-1).sqrt().clamp_min(1e-6)
        err = (f - w).square().mean(-1).sqrt() / den
        bad = (~torch.isfinite(f)).any() | (err > 0.003).any()
        bad = bad | (kv("k_cache") != wk[k]).any() | (kv("v_cache") != wv[k]).any()
        fails.add_(bad.to(torch.int32))
        peak.copy_(torch.maximum(peak, err.max()))
        if (i + 1) % 100 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    n = int(fails.item())
    print("SOAK", shape, "changing_qkv_replays", reps, "failures", n, "max_row_rel_l2_vs_base", float(peak.item()), flush=True)
    if n:
        raise RuntimeError("soak mismatch")
    for i, qkv in enumerate(states):
        data["qkv"].copy_(qkv)
        graph.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        print("SOAK_FINAL_REF", i, ok, flush=True)
        if not ok:
            raise RuntimeError(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--mode", choices=["reference", "soak", "san"], default="reference")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    mod = H.load_module(a.file)
    if a.mode == "soak":
        if a.reps < 2000:
            raise SystemExit("need >= 2000")
        base = H.load_module(str(BASE))
        for shape in FULL8_SCORED + FULL8_NEARBY[:1]:
            soak(mod, base, shape, a.reps)
    elif a.mode == "san":
        for i, shape in enumerate(SAN):
            data = reference.generate_input(seed=3100 + i, **H.parse(shape))
            checked(mod, data, "SAN " + shape)
    else:
        shapes = H.TESTS + H.SCORED + H.NEARBY + FULL8_NEARBY
        for i, shape in enumerate(shapes):
            data = reference.generate_input(seed=8100 + i, **H.parse(shape))
            checked(mod, data, shape)
            g, out = graph_of(mod, data)
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, reference.collect(data, out))
            if not ok:
                raise RuntimeError(msg)
            print("GRAPH_REF", shape, ok, flush=True)
            del g, data, out
            torch.cuda.empty_cache()
    print("GATE_ALL_OK", a.mode, flush=True)


if __name__ == "__main__":
    main()
