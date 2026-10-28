#!/usr/bin/env python3
"""Matched-routing MoE comparison inside decode and in isolated graphs (lab only)."""
import argparse
import importlib.util
import json
import os
import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LAYER = os.path.join(REPO, "problems", "decode_layer")
sys.path.insert(0, LAYER)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

DECODE = os.path.join(LAYER, "rebase", "cand_vj_np2c.py")
HARD5 = os.path.join(REPO, "problems", "moe_w4a16", "rebase", "cand_vj_hard5.py")
HARD3 = os.path.join(REPO, "problems", "moe_w4a16", "rebase", "cand_vj_hard3.py")
TARGETS = [2, 3, 4, 5, 8, 9, 10, 11]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def route_stats(ids):
    local = ids[(ids >= 0) & (ids < 32)].long()
    counts = torch.bincount(local, minlength=32).cpu()
    nz = counts[counts > 0]
    ordered = sorted((int(v) for v in nz), reverse=True)
    return {
        "routes": int(local.numel()),
        "experts": int(nz.numel()),
        "max_bucket": max(ordered, default=0),
        "buckets": ordered,
        "counts": [int(v) for v in counts],
    }


def kernel_record(graph, flush, sink):
    torch.sum(flush, dim=0, out=sink)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    events = sorted(
        (e for e in prof.profiler.kineto_results.events()
         if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
        key=lambda e: e.start_ns(),
    )
    moes = [e for e in events if "moe_fused" in e.name()]
    if len(moes) != 1:
        raise RuntimeError(f"expected one MoE node, got {len(moes)}: {[e.name() for e in events]}")
    moe = moes[0]
    mi = events.index(moe)
    previous = events[mi - 1] if mi else None
    start = min(e.start_ns() for e in events)
    end = max(e.start_ns() + e.duration_ns() for e in events)
    return {
        "duration_ns": moe.duration_ns(),
        "incr_ns": moe.duration_ns() if previous is None else moe.start_ns() + moe.duration_ns() - previous.start_ns() - previous.duration_ns(),
        "span_ns": end - start,
        "previous": None if previous is None else previous.name(),
        "kernels": len(events),
    }


def summarize(records):
    keys = ("duration_ns", "incr_ns", "span_ns")
    out = {k: statistics.median(r[k] for r in records) for k in keys}
    out["min_duration_ns"] = min(r["duration_ns"] for r in records)
    out["max_duration_ns"] = max(r["duration_ns"] for r in records)
    out["previous"] = records[0]["previous"]
    out["kernels"] = records[0]["kernels"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "matched.json"))
    ap.add_argument("--profiles", type=int, default=7)
    ap.add_argument("--indices", default=",".join(str(i) for i in TARGETS))
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--hard3", action="store_true")
    args = ap.parse_args()
    indices = [int(v) for v in args.indices.split(",") if v.strip()]

    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    dmod = lc.load_module(DECODE)
    smod = load(HARD5, "moe_gap_hard5")
    print("PREPARE decode", flush=True)
    dstate = dmod.prepare({k: v.clone() for k, v in weights.items()})
    moe_weights = {
        "w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
        "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
        "post_norm_w": weights["post_expert_norm"],
    }
    print("PREPARE hard5", flush=True)
    sstate = smod.prepare({k: v.clone() for k, v in moe_weights.items()})
    h3ext = None
    if args.hard3:
        h3mod = load(HARD3, "moe_gap_hard3")
        h3defs = tuple(h3mod._main_defines(sstate["sfx"])) + sstate["sfx"]
        h3ext = h3mod._ext(h3defs)
        h3ext.okc_set_pdl(0)
    torch.cuda.synchronize()
    flush = torch.ones(64 * 1024, 1024, device="cuda")
    sink = torch.empty(1024, device="cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    result = {"decode": DECODE, "hard5": HARD5, "profiles": args.profiles, "shapes": []}

    for i in indices:
        text = lc.SCORED[i]
        case = lc.parse_case(text, 4242 + i)
        data = lc.make_data(case, weights)
        T = data["config"]["tokens"]
        seen = {}
        ext = dmod._moe(T)
        original = ext.okc_run

        def intercept(w, scratch, x, ids, tw, out, lo, nloc, grid):
            seen.update(x=x, ids=ids, tw=tw)
            return original(w, scratch, x, ids, tw, out, lo, nloc, grid)

        ext.okc_run = intercept
        try:
            eager = dmod.kernel_fn(data, dstate)
            torch.cuda.synchronize()
        finally:
            ext.okc_run = original
        ok, msg = reference.check_implementation(data, reference.collect(data, eager), weights)
        if not ok:
            raise RuntimeError(f"decode eager failed {text}: {msg}")
        exact = {k: seen[k].clone() for k in ("x", "ids", "tw")}
        del eager, seen
        torch.save(exact, os.path.join(HERE, "results", f"exact_{i}.pt"))
        print(f"SHAPE {i} T={T} {text} stats={route_stats(exact['ids'])}", flush=True)
        variants = {}

        full_graph, full_out = capture(lambda: dmod.kernel_fn(data, dstate))
        variants["full_decode"] = (full_graph, full_out)

        def direct_decode(pdl, coop=2, warm=False):
            def fn():
                ext.okc_set_pdl(pdl)
                ext.okc_set_coop(coop)
                x, ids, tw = exact["x"], exact["ids"], exact["tw"]
                if warm:
                    x, ids, tw = x.clone(), ids.clone(), tw.clone()
                out = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
                ext.okc_run(dstate["ma_w"], dstate["ma_scratch"], x, ids, tw, out, 0, 32, dstate["nsm"])
                return out
            return fn

        pdl = 1 if dmod._pdl(T) else 0
        variants["decode_isolated_pdl"] = capture(direct_decode(pdl, 1))
        variants["decode_isolated_nopdl"] = capture(direct_decode(0, 1))
        variants["decode_isolated_warm"] = capture(direct_decode(pdl, 1, True))
        variants["decode_isolated_coop2"] = capture(direct_decode(0, 2))

        sdata = {
            "hidden_states": exact["x"], "topk_ids": exact["ids"], "topk_weights": exact["tw"],
            "config": {"bs": T, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256,
                       "local_start": 0, "local_count": 32, "top_k": 8, "sharding": "ep8"},
        }
        variants["hard5_isolated"] = capture(lambda: smod.kernel_fn(sdata, sstate))
        if h3ext is not None:
            def h3fn():
                out = torch.empty((T, 4096), dtype=torch.bfloat16, device="cuda")
                h3ext.okc_run(sstate["w"], sstate["scratch"], exact["x"], exact["ids"], exact["tw"], out,
                              0, 32, sstate["grid"])
                return out
            variants["hard3_isolated"] = capture(h3fn)
        if args.native:
            sys.path.insert(0, os.path.join(REPO, "problems", "moe_w4a16"))
            mref = load(os.path.join(REPO, "problems", "moe_w4a16", "reference.py"), f"moe_gap_reference_{i}")
            native = mref.generate_input(T, "ep8", 8242 + i)
            variants["hard5_native"] = capture(lambda: smod.kernel_fn(native, sstate))
            native_stats = route_stats(native["topk_ids"])
        else:
            native_stats = None

        torch.cuda.synchronize()
        d_direct = variants["decode_isolated_nopdl"][1].clone()
        s_direct = variants["hard5_isolated"][1].clone()
        equal = torch.equal(d_direct, s_direct)
        rel = float((d_direct.float() - s_direct.float()).norm() / s_direct.float().norm().clamp_min(1e-30))
        row = {"i": i, "text": text, "T": T, "routing": route_stats(exact["ids"]),
               "native_routing": native_stats, "decode_hard5_equal": equal, "decode_hard5_rel": rel,
               "variants": {}}
        for name, (graph, out) in variants.items():
            records = [kernel_record(graph, flush, sink) for _ in range(args.profiles)]
            row["variants"][name] = summarize(records)
            v = row["variants"][name]
            print(f"  {name:24s} moe {v['duration_ns'] / 1000:8.3f} us incr {v['incr_ns'] / 1000:8.3f} "
                  f"span {v['span_ns'] / 1000:8.3f} prev={v['previous']}", flush=True)
        result["shapes"].append(row)
        json.dump(result, open(args.out, "w"), indent=1)
        print(f"MATCHED shape {i} equal={equal} rel={rel:.3e}", flush=True)
        del variants, full_graph, full_out, data, exact, sdata, d_direct, s_direct
        torch.cuda.empty_cache()
    print("MATCHED_LAB_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
