"""Standalone H200 battery for muse_decode_layer (run on a rented H200 inside the judge image
lmsysorg/sglang:dev-muse-spark-open; NOT a submission, so it may import reference.py and baseline.py).

usage:
  python h200_battery.py [--cand cand_glue.py] [--items all|e2e,stages,sweep,fa3,marlin] [--reps 31]

Items:
  e2e     per scored shape: SGLang baseline layer vs ours, CUDA-graph replay, cold L2 (512 MB read before
          each replay), median of paired ratios (as the judge does), and the load-weighted geo-mean.
  stages  per scored shape: graph time of each stage of our layer alone (qkv+epilogue, FA3, o, boundary,
          router+routing, pooler, pre-norm, Marlin experts, post-norm, unpooler, ffn boundary) -> where
          the time goes, and how much the chain loses to launch latency (sum of stages vs whole).
  sweep   the candidate's own in-prepare sweep (cand._tune) but on judge-like inputs instead of synthetic.
  fa3     FA3 alone per scored shape with num_splits / pack_gqa variants (sliding shapes are latency bound).
  marlin  Marlin breakdown per T (align, gemm1, silu, gemm2) under the layer's real (skewed) routing.

For nsys:  nsys profile -t cuda --cuda-graph-trace=node python h200_battery.py --items e2e --reps 5
  (inter-kernel gaps; whether PDL edges overlap; side-stream concurrency of router / gate GEMM).
For ncu:   ncu --set full -k regex:"_qkv_kernel|_skinny_kernel|_o_kernel" -c 30 python h200_battery.py --items stages --reps 3
  (dram__throughput vs 4.3 TB/s, split-K tail, registers/occupancy of the fused epilogues).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import statistics
import sys
import time

import torch

def triton_cdiv(a, b):
    return -(-a // b)


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402

SCORED = [  # (load, batch, q_len, layer, weight)
    ("decode 1", 1, 1, "sliding", 46), ("decode 1", 1, 1, "full", 16),
    ("decode 16", 16, 1, "sliding", 46), ("decode 16", 16, 1, "full", 16),
    ("decode 32", 32, 1, "sliding", 46), ("decode 32", 32, 1, "full", 16),
    ("verify 1", 1, 8, "sliding", 46), ("verify 1", 1, 8, "full", 16),
    ("verify 16", 16, 8, "sliding", 46), ("verify 16", 16, 8, "full", 16),
    ("verify 32", 32, 8, "sliding", 46), ("verify 32", 32, 8, "full", 16),
]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def case_of(batch, q_len, layer, seed):
    case = dict(batch=batch, ctx=80000, layer=layer, page=1, dist="soft", seed=seed)
    if q_len > 1:
        case["q_len"] = q_len
    if batch > 1:
        case["spread"] = "agentic"
    return case


def make_data(case, weights):
    return R.generate_input(**{**case, **R.case_fields(case, weights)})


class Graph:
    def __init__(self, fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.out = fn()

    def time(self, flush):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        flush.sum()
        a.record()
        self.g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1e3


def paired(ga, gb, flush, reps):
    """Judge-style: median over pairs (order swapped each rep) of ta / tb; also each side's median."""
    ra, rb, ratios = [], [], []
    for i in range(reps):
        if i % 2 == 0:
            ta, tb = ga.time(flush), gb.time(flush)
        else:
            tb, ta = gb.time(flush), ga.time(flush)
        ra.append(ta)
        rb.append(tb)
        ratios.append(ta / tb)
    return statistics.median(ra), statistics.median(rb), statistics.median(ratios)


def item_e2e(cand, base, weights, cs, bs, flush, reps):
    print("\n== e2e: SGLang vs ours (graph replay, cold L2; times include ~4 us graph fixed cost)")
    print(f"{'shape':34s} {'sglang':>8s} {'ours':>8s} {'speedup':>8s}")
    loads = {}
    for i, (load_name, batch, q_len, layer, w) in enumerate(SCORED):
        data = make_data(case_of(batch, q_len, layer, 1000 + i), weights)
        gb = Graph(lambda: base.kernel_fn(data, bs))
        gc = Graph(lambda: cand.kernel_fn(data, cs))
        tb, tc, sp = paired(gb, gc, flush, reps)
        print(f"{load_name + ' ' + layer:34s} {tb:8.1f} {tc:8.1f} {sp:8.3f}x", flush=True)
        lb, lc = loads.get(load_name, (0.0, 0.0))
        loads[load_name] = (lb + w * (tb - 4.0), lc + w * (tc - 4.0))
        del gb, gc, data
        torch.cuda.empty_cache()
    geo = math.exp(sum(math.log(b / c) for b, c in loads.values()) / len(loads))
    for k, (b, c) in loads.items():
        print(f"  load {k:10s} sglang {b / 1e3:7.2f} ms ours {c / 1e3:7.2f} ms  {b / c:.3f}x")
    print(f"  geo-mean speedup over loads (4 us fixed cost removed): {geo:.3f}x")


def item_stages(cand, weights, cs, flush, reps):
    """Each stage of the candidate's layer alone, from the candidate's own stage functions."""
    print("\n== stages: our layer, each stage alone (graph replay, cold L2, median us; ~4 us fixed cost each)")
    for i, (load_name, batch, q_len, layer, w) in enumerate(SCORED):
        data = make_data(case_of(batch, q_len, layer, 2000 + i), weights)
        T = batch * q_len
        plan = cand._plan_for(cs, T)
        pdl = plan["pdl"]
        # run once eagerly to get every intermediate
        cs["dbg"] = {}
        cand._layer(data, cs, plan)
        torch.cuda.synchronize()
        d = cs.pop("dbg")
        q8 = d["q8"]
        cfg = data["config"]
        stages = {"whole": lambda: cand._layer(data, cs, plan)}
        attn_c = cand._attn_choice(cs, cfg, data["page_table"].shape, plan) if hasattr(cand, "_attn_choice") else ("fa3",)
        if attn_c[0] == "k1":
            qkv = cand._gemm(data["attn_input"], cs["qkv_gate"], plan["qkv"], cs, pdl)
            stages["qkv_plain"] = lambda: cand._gemm(data["attn_input"], cs["qkv_gate"], plan["qkv"], cs, pdl)
            stages["k1_attn"] = lambda: cand._ad_run_k1(data, qkv.view(cfg["batch"], cfg["q_len"], -1), attn_c[1], cs)
            stages["o_plain"] = lambda: cand._gemm(d["attn"], cs["o"], ("skinny", plan["o"][1]) if plan["o"][0] != "cublas" else plan["o"], cs, pdl)
        else:
            stages["qkv"] = lambda: cand._qkv_stage(data, cs, plan, q8, pdl, False)
            stages["fa3"] = lambda: cand._attention(data, q8, cs)
            stages["o"] = lambda: cand._o_stage(d["attn"], d["gate"], cs, plan, pdl)
        if cs.get("ms") is not None:
            stages["ms_moe"] = lambda: cand._ms_moe(d["xm"], d["lids"], d["tw"], cs["ms"])
        stages.update({
            "pooler": lambda: cand._gemm(d["h"], cs["pooler"], ("skinny", plan["pooler"][1]) if plan["pooler"][0] != "cublas" else plan["pooler"], cs, pdl),
            "marlin": lambda: cand._experts_marlin(d["xm"], d["tw"], d["lids"], cs),
            "routing": lambda: cand._routing_kernel[(triton_cdiv(T, cand.ROUTE_BT),)](
                d["logits"], cs["router_bias"], d["ids"].clone(), d["tw"].clone(), d["lids"].clone(), data["local_start"], T,
                cand.ROUTER_MULT, cand.ROUTE_EPS, BT=cand.ROUTE_BT, NE=256, K=8, NLOCAL=32, USE_PDL=False, num_warps=4),
            "unpooler": lambda: cand._gemm(d["mo"], cs["unpooler_slice"] if T <= 8 else cs["unpooler"],
                                           plan["unpooler"], cs, pdl),
        })
        row = []
        for name, fn in stages.items():
            try:
                g = Graph(fn)
                ts = sorted(g.time(flush) for _ in range(reps))
                row.append(f"{name}={ts[len(ts) // 2]:.1f}")
                del g
            except Exception as e:  # noqa: BLE001
                row.append(f"{name}=ERR({type(e).__name__})")
        print(f"{load_name + ' ' + layer:22s} " + " ".join(row), flush=True)
        del data, d
        torch.cuda.empty_cache()


def item_sweep(cand, weights, cs):
    print("\n== sweep on judge-like inputs (cand._tune with SWEEP_SHAPES' synthetic inputs replaced)")
    orig = cand._synthetic_input

    def judge_like(batch, q_len, ctx, layer, dev, seed=0, kv_scale=1.0):
        return make_data(case_of(batch, q_len, layer, 3000 + seed), weights)

    cand._synthetic_input = judge_like
    try:
        cand._tune(cs)
    finally:
        cand._synthetic_input = orig


def item_fa3(weights, flush, reps):
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    print("\n== FA3 alone: num_splits x pack_gqa (us)")
    for i, (load_name, batch, q_len, layer, w) in enumerate(SCORED):
        data = make_data(case_of(batch, q_len, layer, 4000 + i), weights)
        cfg = data["config"]
        T = cfg["tokens"]
        q = torch.randn((T, 16, 64), device="cuda").to(torch.float8_e4m3fn)
        win = cfg["window"]
        row = []
        for ns in (0, 1, 2, 4, 8, 16, 32):
            for pg in (None, True, False):
                kw = dict(num_splits=ns)
                if pg is not None:
                    kw["pack_gqa"] = pg
                try:
                    def fn():
                        return flash_attn_with_kvcache(
                            q=q, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=q_len,
                            softmax_scale=0.125 * 5.4730064863875, causal=True,
                            window_size=(win - 1, 0) if win else (-1, -1),
                            scheduler_metadata=data["scheduler_metadata"] if ns == 0 and pg is None else None, **kw)
                    g = Graph(fn)
                    ts = sorted(g.time(flush) for _ in range(reps))
                    row.append(f"s{ns}{'' if pg is None else ('P' if pg else 'p')}={ts[len(ts) // 2]:.1f}")
                    del g
                except Exception as e:  # noqa: BLE001
                    row.append(f"s{ns}{pg}=ERR")
        print(f"{load_name + ' ' + layer:22s} " + " ".join(row), flush=True)


def item_marlin(cand, weights, cs, flush, reps):
    print("\n== Marlin breakdown per T under real routing (us; graph of each op alone)")
    seen = set()
    for i, (load_name, batch, q_len, layer, w) in enumerate(SCORED):
        T = batch * q_len
        if T in seen:
            continue
        seen.add(T)
        data = make_data(case_of(batch, q_len, "sliding", 5000 + i), weights)
        plan = cand._plan_for(cs, T)
        cs["dbg"] = {}
        cand._layer(data, cs, plan)
        torch.cuda.synchronize()
        d = cs.pop("dbg")
        lids = d["lids"]
        n_local = int((lids >= 0).sum())
        n_distinct = int(torch.unique(lids[lids >= 0]).numel())
        g = Graph(lambda: cand._experts_marlin(d["xm"], d["tw"], lids, cs))
        ts = sorted(g.time(flush) for _ in range(reps))
        g2 = Graph(lambda: cand.moe_align_block_size(lids, cand._block_size_m(T), 256))
        ts2 = sorted(g2.time(flush) for _ in range(reps))
        print(f"T{T:4d} routes={n_local:4d} distinct={n_distinct:3d} experts(total)={ts[len(ts) // 2]:.1f} "
              f"align={ts2[len(ts2) // 2]:.1f}  floor@4.3TB/s={n_distinct * 28.3e6 / 4.3e12 * 1e6:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(HERE, "cand_final.py"))
    ap.add_argument("--items", default="e2e,stages")
    ap.add_argument("--reps", type=int, default=31)
    args = ap.parse_args()
    items = {"e2e", "stages", "sweep", "fa3", "marlin"} if args.items == "all" else set(args.items.split(","))
    print(torch.cuda.get_device_name(), torch.__version__)
    cand = load(args.cand, "cand")
    cand.TUNE = "sweep" in items  # the in-prepare sweep only when asked
    weights = R.generate_weights(R.WEIGHTS_SEED)
    t0 = time.time()
    cs = cand.prepare({k: v.clone() for k, v in weights.items()})
    print(f"cand prepare {time.time() - t0:.1f}s")
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    if "e2e" in items:
        base = load(os.path.join(HERE, "baseline.py"), "baseline")
        bs = base.prepare({k: v.clone() for k, v in weights.items()})
        item_e2e(cand, base, weights, cs, bs, flush, args.reps)
        del bs
        torch.cuda.empty_cache()
    if "stages" in items:
        item_stages(cand, weights, cs, flush, args.reps)
    if "fa3" in items:
        item_fa3(weights, flush, args.reps)
    if "marlin" in items:
        item_marlin(cand, weights, cs, flush, args.reps)
    if "sweep" in items:
        item_sweep(cand, weights, cs)


if __name__ == "__main__":
    main()
