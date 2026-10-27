"""Standalone H200 battery for muse_prefill_layer (for a rented H200; NOT a submission).

PINNED COPY for the rental toolkit (h200/candidates/prefill_layer/tools/battery.py; tools/ is outside the
tournament / preflight globs).
Source: problems/prefill_layer/h200_battery.py sha256 aadd7a4b7613e735965f9c21c2549c78755c0b7164052765025f700d11e7f6bf.
Changes vs the source: reference.py / baseline.py / tests/ come from problems/prefill_layer (OKC_PREFILL_DIR overrides),
the default --cand is the pinned ../10_f1.py, and --what replay prints a `METRIC ...` summary line
(eager_ok, replay_pass, replay_fail, worst_err) for run_all.py.
Example (repo root): python h200/candidates/prefill_layer/tools/battery.py --what replay --shape 5 --reps 12

Run from this directory inside the judge image (lmsysorg/sglang:dev-muse-spark-open):

  python h200_battery.py --what all            # sweeps (MoE wide, attention, misc) + judge-like e2e vs baseline
  python h200_battery.py --what e2e            # paired CUDA-graph timing of cand vs baseline.py per scored shape
  python h200_battery.py --what moe --wide     # MoE GEMM config sweep, wide config space, more reps
  python h200_battery.py --what ir             # TTGIR/PTX/SASS + regs/spills of the MoE GEMM winners
  ncu --set full -k regex:_moe_gemm -c 4 python h200_battery.py --what ncu_moe --T 16384
  nsys profile -o pf python h200_battery.py --what nsys --shape 5

The battery may import reference.py / baseline.py (it is not a submission). Inputs come from
reference.generate_weights / generate_input, as the judge builds them (router seed: --router-seed).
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

PINNED_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # h200/candidates/prefill_layer
HERE = os.environ.get("OKC_PREFILL_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(PINNED_DIR))), "problems", "prefill_layer")
sys.path.insert(0, HERE)
import reference  # noqa: E402

SHAPES = [  # (batch, ctx, layer, q_len, weight): TASK.md's scored shapes
    (1, 80000, "sliding", 753, 46), (1, 80000, "full", 753, 16), (4, 80000, "sliding", 753, 46),
    (4, 80000, "full", 753, 16), (1, 0, "full", 16384, 16), (1, 32768, "sliding", 16384, 138),
    (1, 32768, "full", 16384, 16), (1, 65536, "full", 16384, 16),
]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def case_of(shape, weights, seed):
    b, ctx, layer, L, _ = shape
    c = dict(batch=b, ctx=ctx, layer=layer, q_len=L, page=1, dist="soft", spread="agentic" if b > 1 else "fixed",
             seed=seed)
    c["local_start"] = reference.case_fields(c, weights)["local_start"]
    return c


def graph_of(fn):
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
    torch.cuda.synchronize()
    return g


def paired(ga, gb, flush, reps):
    """Judge-like: alternate replays (cold L2 before each), median of paired ratios a/b."""
    ta, tb = [], []
    for i in range(reps):
        order = (ga, gb) if i % 2 == 0 else (gb, ga)
        res = {}
        for g in order:
            flush.add_(1.0)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            torch.cuda.synchronize()
            res[id(g)] = e0.elapsed_time(e1) * 1e3
        ta.append(res[id(ga)])
        tb.append(res[id(gb)])
    ratios = [a / b for a, b in zip(ta, tb)]
    return statistics.median(ta), statistics.median(tb), statistics.median(ratios)


def run_e2e(cand, base, weights, args):
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    st_c = cand.prepare({k: v.clone() for k, v in weights.items()})
    st_b = base.prepare({k: v.clone() for k, v in weights.items()})
    loads = {}
    print(f"{'shape':40s} {'sglang':>9s} {'cand':>9s} {'speedup':>8s}  check")
    for i, shape in enumerate(SHAPES):
        if args.shape is not None and i != args.shape:
            continue
        c = case_of(shape, weights, seed=100 + i)
        data_c = reference.generate_input(**c)
        data_b = reference.generate_input(**c)
        out = cand.kernel_fn(data_c, st_c)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data_c, reference.collect(data_c, out), weights)
        gc = graph_of(lambda: cand.kernel_fn(data_c, st_c))
        gb = graph_of(lambda: base.kernel_fn(data_b, st_b))
        t_c, t_b, r = paired(gb, gc, flush, args.reps)
        loads.setdefault(shape[1:4] if shape[3] == 16384 else (shape[0],), []).append((shape[4], t_b, t_c))
        print(f"B{shape[0]} ctx{shape[1]} {shape[2]:7s} L{shape[3]:<6d} w{shape[4]:<4d} {t_c:9.1f} {t_b:9.1f} {r:7.3f}x  "
              f"{'PASS' if ok else 'FAIL ' + msg[:60]}", flush=True)
        del gc, gb, data_c, data_b, out
        torch.cuda.empty_cache()


def run_sweeps(cand, weights, args, what):
    cand.TUNE = False
    cand.TUNE_REPS = args.reps
    state = cand.prepare({k: v.clone() for k, v in weights.items()})
    if args.wide:
        # a wider MoE config space than the in-prepare sweep
        base1, base2 = cand._gemm1_cfgs, cand._gemm2_cfgs

        def wide(base):
            def f(tb):
                out = list(base(tb))
                bms = (32, 64) if tb <= 753 else (64, 128)
                for bm in bms:
                    for bn in (64, 128, 256):
                        for bk in (64, 128):
                            for nw in (4, 8):
                                for ns in (2, 3, 4, 5):
                                    for sw in (0, 1):
                                        c = (bm, bn, bk, sw, nw, ns, 1)
                                        if c not in out and bn * bk * ns <= 128 * 128 * 4:
                                            out.append(c)
                return out
            return f
        cand._gemm1_cfgs, cand._gemm2_cfgs = wide(base1), wide(base2)
    t0 = time.time()
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device="cuda")
    lines, bad = [], []
    budget = 1e9
    if what in ("moe", "all"):
        cand._tune_moe(state, flush, lines, bad, t0, budget)
    if what in ("attn", "all"):
        cand._tune_attn(state, flush, lines, bad, t0, budget)
    if what in ("misc", "all"):
        cand._tune_misc(state, flush, lines, bad, t0)
    print("\n".join(lines))
    print(f"{len(bad)} rejected:\n  " + "\n  ".join(bad))
    print("[plan] " + "; ".join(f"{k}:{v}" for k, v in sorted(state["tuned"].items(), key=str)))


def run_ir(cand, weights, args):
    """sm_90a TTGIR/PTX of every swept MoE GEMM config + ptxas regs/spills/smem (dumped to /tmp/pf_ir)."""
    sys.path.insert(0, os.path.join(HERE, "tests"))
    from xcompile import xcompile
    os.makedirs("/tmp/pf_ir", exist_ok=True)
    sig = dict(a_ptr="*bf16", w_ptr="*u8", sf_ptr="*fp8e4nv", gs_ptr="*fp32", out_ptr="*bf16",
               sorted_ptr="*i32", bexp_ptr="*i32", total_ptr="*i32", N="i32", K="i32", n_routes="i32",
               up_off="i32", stride_am="i32", stride_we="i64", stride_wn="i32", stride_se="i64", stride_sn="i32",
               stride_om="i32")
    seen = set()
    for tb in cand.T_BUCKETS:
        for which, cfgs in ((1, cand._gemm1_cfgs(tb)), (2, cand._gemm2_cfgs(tb))):
            for cfg in cfgs:
                if (which, cfg) in seen:
                    continue
                seen.add((which, cfg))
                bm, bn, bk, sw, nw, ns, asm = cfg
                g = which == 1
                ce = dict(GATED=g, GATHER=g, SCATTER=not g, SWAP=bool(sw), WBF16=False, ASM=bool(asm), BM=bm,
                          BN=bn, BK=bk)
                name = f"/tmp/pf_ir/g{which}_{cand._fmt_cfg(cfg)}"
                info, _ = xcompile(cand._moe_gemm_kernel, sig, ce, num_warps=nw, num_stages=ns,
                                   nodiv=("n_routes",), dump=name)
                print(f"g{which} {cand._fmt_cfg(cfg):22s} {info}")


def run_ncu_moe(cand, weights, args):
    """A few launches of the chosen MoE path at --T for ncu (-k regex:_moe_gemm)."""
    cand.TUNE = False
    state = cand.prepare({k: v.clone() for k, v in weights.items()})
    T = args.T
    gen = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn((T, cand.D_EXPERT), generator=gen, device="cuda").to(torch.bfloat16)
    ids, w, lid, *_ = cand._synth_routing(T, state, gen, "cuda")
    choice = state["tuned"].get(("moe", cand._t_bucket(T)), cand._default_moe(cand._t_bucket(T)))
    print("choice", choice)
    for _ in range(3):
        state["cnt"].zero_()
        cand._synth_routing(T, state, gen, "cuda")
        if choice[0] == "marlin":
            cand._moe_marlin(x, w, lid, state)
            state["cnt"].zero_()
        else:
            cand._moe_ours(x, w, lid, state, choice)
    torch.cuda.synchronize()


def run_replay(cand, weights, args):
    """Judge-like recheck: capture kernel_fn on one input, copy fresh inputs into it, replay, check each
    repetition with reference.check_implementation (check 2 failed exactly this at T=16384 with the deq path)."""
    import ast
    cand.TUNE = False
    state = cand.prepare({k: v.clone() for k, v in weights.items()})
    shape = SHAPES[args.shape if args.shape is not None else 4]
    T = shape[0] * shape[3]
    if args.moe:
        choice = ast.literal_eval(args.moe)
        state["tuned"][("moe", cand._t_bucket(T))] = choice
        if choice[0] in ("deq", "gmm") and "scratch13" not in state:
            state["scratch13"] = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device="cuda")
            state["scratch2"] = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device="cuda")
    static = reference.generate_input(**case_of(shape, weights, seed=500))
    out = cand.kernel_fn(static, state)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(static, reference.collect(static, out), weights)
    print("eager ", "PASS" if ok else "FAIL", msg[:150], flush=True)
    import re as _re
    tally = {"eager_ok": int(bool(ok)), "replay_pass": 0, "replay_fail": 0, "worst_err": 0.0}

    def _err(m):
        e = _re.search(r"update relative L2 error ([0-9.eE+-]+)", m)
        return float(e.group(1)) if e else float("nan")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cand.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = cand.kernel_fn(static, state)
    for rep in range(args.reps):
        fresh = reference.generate_input(**case_of(shape, weights, seed=600 + rep))
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                static[k].copy_(v)
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(static, reference.collect(static, gout), weights)
        print(f"replay {rep} local_start={int(fresh['local_start'])}", "PASS" if ok else "FAIL", msg[:150], flush=True)
        tally["replay_pass" if ok else "replay_fail"] += 1
        e = _err(msg)
        if e == e:
            tally["worst_err"] = max(tally["worst_err"], e)
    print("METRIC " + " ".join(f"{k}={v}" for k, v in tally.items()), flush=True)
    if tally["replay_fail"] or not tally["eager_ok"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(PINNED_DIR, "10_f1.py"))
    ap.add_argument("--base", default=os.path.join(HERE, "baseline.py"))
    ap.add_argument("--what", default="all", choices=["all", "e2e", "moe", "attn", "misc", "ir", "ncu_moe", "nsys", "replay"])
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--shape", type=int, default=None)
    ap.add_argument("--T", type=int, default=16384)
    ap.add_argument("--router-seed", type=int, default=None)
    ap.add_argument("--moe", default=None, help="force a MoE choice repr, e.g. the check-2 pick: "
                    "\"('deq', (128, 128, 64, 0, 8, 3, 0), (128, 256, 64, 0, 8, 3, 0), 132, 132)\"")
    args = ap.parse_args()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, router_seed=args.router_seed)
    cand = load(args.cand, "cand")
    print(f"{torch.cuda.get_device_name()} torch {torch.__version__}")
    if args.what in ("moe", "attn", "misc", "all"):
        run_sweeps(cand, weights, args, args.what)
    if args.what in ("e2e", "all", "nsys"):
        cand = load(args.cand, "cand2")
        cand.TUNE = args.what != "nsys"
        run_e2e(cand, load(args.base, "baseline"), weights, args)
    if args.what == "ir":
        run_ir(cand, weights, args)
    if args.what == "ncu_moe":
        run_ncu_moe(cand, weights, args)
    if args.what == "replay":
        run_replay(cand, weights, args)


if __name__ == "__main__":
    main()
