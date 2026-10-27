"""H200 battery for muse_attention_decode (standalone; run on a rented H200 inside the judge image
lmsysorg/sglang:dev-muse-spark-open, from this directory).

  python h200_battery.py [--cand cand_fused_v1.py] [--items 1,2,3,4,5,6] [--budget 900]

Items (each prints a compact table; all timings are CUDA-graph replays with a 512 MB L2 flush before each
replay, median of --reps, like the judge):
  1 judge-like per-shape table: SGLang baseline.py vs the candidate's kernel_fn (its frozen/tuned table)
    on reference.generate_input data (soft/coherent dists), with correctness via reference.check_implementation.
  2 the candidate's own import sweep (_tune) with a long budget and every stage-2 knob (what checks run in 200 s).
  3 gather-bandwidth ceiling on the d32-full pool: row bytes 64/128, BLOCK_N 32/64/128, stages 1..4, CTA count.
  4 FA3 knobs per full shape: num_splits {0,1,2,4,8,16,32,64}, pack_gqa {None,True,False}, metadata on/off.
  5 nearby shapes (batch 8/24/48, ctx 40K-120K, page 16/64, kv_scale 1/64, dp heads): candidate vs baseline.
  6 ncu commands to profile FA3 flash_fwd and K1 at d32/v32 full (printed, run them by hand: ncu needs root).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference  # noqa: E402  (fine here: this is not a submission)

SCORED = []
for _b in (1, 16, 32):
    for _l in (1, 8):
        for _layer, _dist in (("sliding", "soft"), ("full", "coherent")):
            kw = dict(batch=_b, ctx=80000, heads="tp8", layer=_layer, page=1, dist=_dist, q_len=_l)
            if _b > 1:
                kw["spread"] = "agentic"
            SCORED.append(kw)
NEARBY = [
    dict(batch=8, ctx=80000, heads="tp8", layer="sliding", page=1, spread="agentic", dist="soft"),
    dict(batch=8, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", dist="coherent"),
    dict(batch=24, ctx=60000, heads="tp8", layer="full", page=1, spread="agentic", q_len=8, dist="soft"),
    dict(batch=48, ctx=40000, heads="tp8", layer="full", page=1, spread="agentic", dist="soft"),
    dict(batch=2, ctx=120000, heads="tp8", layer="full", page=1, q_len=4, dist="soft"),
    dict(batch=16, ctx=80000, heads="tp8", layer="sliding", page=16, spread="agentic", q_len=8, dist="soft"),
    dict(batch=16, ctx=30000, heads="tp8", layer="full", page=64, spread="agentic", dist="soft", kv_scale=1 / 64),
    dict(batch=3, ctx=70000, heads="dp", layer="full", page=1, dist="soft"),
    dict(batch=64, ctx=80000, heads="tp8", layer="sliding", page=1, spread="agentic", dist="soft"),
    dict(batch=4, ctx=80000, heads="tp8", layer="full", page=1, spread="agentic", q_len=8, dist="coherent"),
]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_FLUSH = None


def gtime(fn, reps):
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        _FLUSH.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ev)


def label(kw):
    return (f"{kw['layer'][:5]} B{kw['batch']} L{kw.get('q_len', 1)} ctx{kw['ctx']} p{kw.get('page', 64)}"
            f"{' ' + kw['heads'] if kw['heads'] != 'tp8' else ''}{' s' + str(kw['kv_scale']) if 'kv_scale' in kw else ''}")


def item_compare(cand, base, shapes, reps, title):
    empty = gtime(lambda: torch.zeros(1, device="cuda").add_(1), reps)
    print(f"== {title}  (empty graph {empty:.2f} us; the judge subtracts ~4 us of graph cost from both sides)")
    print(f"{'shape':40s} {'sglang':>8s} {'cand':>8s} {'speedup':>8s} {'(minus 4us)':>11s}  check")
    for kw in shapes:
        data = reference.generate_input(seed=1234, **kw)
        out = cand.kernel_fn(data)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        tb = gtime(lambda: base.kernel_fn(data), reps) if base is not None else float("nan")
        tc = gtime(lambda: cand.kernel_fn(data), reps)
        print(f"{label(kw):40s} {tb:8.2f} {tc:8.2f} {tb / tc:8.3f} {(tb - 4) / max(tc - 4, 0.1):11.3f}  "
              f"{'PASS' if ok else 'FAIL'} {msg.split(' [')[0][-40:]}", flush=True)
        del data
        torch.cuda.empty_cache()


def item_gather(cand, reps):
    print("== gather ceiling on the d32-full pool (K+V rows via the page table, no math)")
    data = cand._synth(32, 1, False, torch.device("cuda"), seed=5)
    nbytes = 2 * int(data["seq_lens"].sum()) * 128
    pt = data["page_table"]
    for rowb in (128, 64):
        ng = 128 // rowb
        for bn in (32, 64, 128):
            for st in (1, 2, 3, 4):
                row = []
                for ctas in (132, 264, 528, 1056, 2112):
                    ch = cand._chunk_for(80000, 32, ng, ctas, bn)
                    g0 = -(-pt.shape[1] // ch)
                    o = torch.empty(g0 * 32 * ng, device="cuda")
                    try:
                        t = gtime(lambda: cand._gather_kernel[(g0, 32 * ng)](
                            pt, data["k_cache"], data["v_cache"], data["seq_lens"], o, pt.stride(0), ch,
                            ROWB=rowb, HKV=2, BLOCK_N=bn, STAGES=st, num_warps=4), reps)
                        row.append(f"{ctas}:{nbytes / t / 1e6:.2f}")
                    except Exception as e:  # noqa: BLE001
                        row.append(f"{ctas}:ERR({type(e).__name__})")
                print(f"rows {rowb}B bn{bn} st{st}: TB/s by CTAs " + " ".join(row), flush=True)


def item_fa3(cand, reps):
    if not cand._HAS_FA3:
        print("== FA3 knobs: sgl_kernel not importable")
        return
    print("== FA3 knobs per full shape (FA3 call only, q pre-quantized)")
    for kw in SCORED:
        if kw["layer"] != "full":
            continue
        data = reference.generate_input(seed=99, **kw)
        cfg = data["config"]
        q8 = cand._pre(data)
        row = []
        for ns in (0, 1, 2, 4, 8, 16, 32, 64):
            for pack in (None, True, False):
                for meta in ((True, False) if ns == 0 else (False,)):
                    try:
                        fn = (lambda ns=ns, pack=pack, meta=meta: cand._fa3(
                            q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
                            max_seqlen_q=cfg["q_len"], softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
                            causal=True, scheduler_metadata=data["scheduler_metadata"] if meta else None,
                            num_splits=ns, pack_gqa=pack))
                        row.append(f"ns{ns}/p{pack}/m{int(meta)}:{gtime(fn, reps):.1f}")
                    except Exception as e:  # noqa: BLE001
                        row.append(f"ns{ns}/p{pack}:ERR({type(e).__name__})")
        print(f"{label(kw)}: " + " ".join(row), flush=True)
        del data
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(HERE, "cand_fused_v1.py"))
    ap.add_argument("--items", default="1,2,3,4,5,6")
    ap.add_argument("--budget", type=float, default=900.0)
    ap.add_argument("--reps", type=int, default=25)
    args = ap.parse_args()
    items = {int(x) for x in args.items.split(",")}
    print(f"torch {torch.__version__} {torch.cuda.get_device_name()}", flush=True)
    cand = load(args.cand, "cand")
    cand.TUNE = False
    try:
        base = load(os.path.join(HERE, "baseline.py"), "baseline")
    except Exception as e:  # noqa: BLE001
        print(f"baseline.py not importable here ({type(e).__name__}); candidate times only")
        base = None
    t0 = time.time()
    if 2 in items:
        print("== candidate sweep (_tune) with a long budget", flush=True)
        table = cand._tune(budget=args.budget)
        cand._TABLE.update(table)
        print("TABLE = " + repr(dict(sorted(table.items()))), flush=True)
    if 1 in items:
        item_compare(cand, base, SCORED, args.reps, "scored shapes, judge-like")
    if 3 in items:
        item_gather(cand, args.reps)
    if 4 in items:
        item_fa3(cand, args.reps)
    if 5 in items:
        item_compare(cand, base, NEARBY, args.reps, "nearby shapes")
    if 6 in items:
        print("== ncu (run by hand; needs root / perf counters):")
        print("  ncu --set full -k regex:flash_fwd -c 3 -o fa3_v32 python h200_battery.py --items 1  # then open in ncu-ui")
        print("  ncu --set full -k regex:_k1 -c 3 -o k1_v32 python h200_battery.py --items 1")
        print("  metrics to read: dram__throughput.avg.pct_of_peak_sustained_elapsed, "
              "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / requests, smsp__warp_issue_stalled_long_scoreboard, "
              "sm__pipe_tensor_op_hmma_cycles_active, smsp__inst_executed_pipe_xu (MUFU), achieved occupancy, regs.")
    print(f"battery done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
