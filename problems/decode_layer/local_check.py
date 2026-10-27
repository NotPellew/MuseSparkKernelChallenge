"""Local judge-alike for muse_decode_layer: correctness via reference.check_implementation.

usage (always under the shared GPU lock):
  flock /tmp/okc_gpu.lock .venv-judge/bin/python problems/decode_layer/local_check.py <cand.py> \
      [--cases tests|scored|nearby|small|"batch 1, ctx 10, layer sliding;..."] [--graph] [--time]

--graph also captures kernel_fn in a CUDA graph and replays it on a fresh input (graph safety).
--time  prints CUPTI-span µs of a graph replay (sanity only: never tune on these numbers).
The reference may be imported here (local harness), never by a submission.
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
import reference  # noqa: E402

TESTS = """batch 1, ctx 10, layer sliding
batch 1, ctx 3000, layer full
batch 8, ctx 2047, layer sliding
batch 9, ctx 5000, layer sliding, spread mixed, page 1
batch 3, ctx 6000, layer full, q_len 8, dist outliers
batch 5, ctx 5000, layer sliding, q_len 8, spread mixed, page 1
batch 33, ctx 20000, layer full, spread mixed, page 1
batch 2, ctx 300000, layer sliding, q_len 8
batch 1, ctx 1048576, layer full, q_len 8
batch 4, ctx 7000, layer sliding, q_len 8, page 1, kv_scale 0.015625
batch 1, ctx 80000, layer full, dist soft, page 1
batch 4, ctx 6000, layer sliding, q_len 8, dist soft
batch 16, ctx 20000, layer full, spread mixed, dist soft, page 1""".splitlines()

SCORED = [f"batch {b}, ctx 80000, layer {l}, page 1{', q_len 8' if v else ''}"
          f"{', spread agentic' if b > 1 else ''}, dist soft"
          for v in (0, 1) for b in (1, 16, 32) for l in ("sliding", "full")]

# Nearby shapes the final review may rerun: other batch sizes, contexts, page sizes, kv scales.
NEARBY = """batch 2, ctx 80000, layer sliding, page 1, dist soft
batch 7, ctx 30000, layer full, page 1, spread agentic, dist soft
batch 24, ctx 40000, layer sliding, page 1, spread agentic, dist soft
batch 2, ctx 50000, layer full, page 1, q_len 8, dist soft
batch 12, ctx 9000, layer sliding, page 64, q_len 8, spread agentic
batch 40, ctx 4000, layer full, page 1, spread agentic, kv_scale 0.015625
batch 20, ctx 3000, layer sliding, page 16, q_len 8, spread mixed""".splitlines()

SMALL = [TESTS[0], TESTS[4]]


def parse_case(text: str, seed: int) -> dict:
    case = {"seed": seed}
    for part in text.split(","):
        key, val = part.strip().split(" ", 1)
        if key in ("batch", "ctx", "page", "q_len"):
            case[key] = int(val)
        elif key == "kv_scale":
            case[key] = float(val)
        else:
            case[key] = val
    return case


def load_module(path):
    spec = importlib.util.spec_from_file_location("cand_" + os.path.basename(path).replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_data(case, weights):
    fields = reference.case_fields(case, weights)  # local_start = the busiest 32-expert range
    return reference.generate_input(**{**case, **fields})


def check(mod, state, case, weights):
    data = make_data(case, weights)
    out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    raw = reference.collect(data, out)
    return reference.check_implementation(data, raw, weights)


def _cupti_span_us(g, flush, reps):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            flush.neg_()
            g.replay()
        torch.cuda.synchronize()
    evs = sorted((e for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0),
                 key=lambda e: e.start_ns())
    spans, cur = [], None
    for e in evs:
        if "neg_kernel" in e.name():
            if cur:
                spans.append(cur[1] - cur[0])
            cur = None
        else:
            s0, s1 = e.start_ns(), e.start_ns() + e.duration_ns()
            cur = (s0, s1) if cur is None else (min(cur[0], s0), max(cur[1], s1))
    if cur:
        spans.append(cur[1] - cur[0])
    return statistics.median(spans) / 1e3, len(spans)


def graph_check(mod, state, case, weights, do_time=False, reps=20):
    """Capture kernel_fn on one input, refill the static input with a fresh one, replay, check."""
    data = make_data(case, weights)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    fresh = make_data({**case, "seed": case["seed"] + 1}, weights)
    for k, v in fresh.items():
        if isinstance(v, torch.Tensor):
            data[k].copy_(v)
    g.replay()
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(fresh, reference.collect(data, out), weights)
    t = None
    if do_time:
        flush = torch.empty(256 * 2**20 // 4, device="cuda")
        t = _cupti_span_us(g, flush, reps)
    del g
    return ok, msg, t


def override_plans(mod, state, kind):
    plans = state["plans"]
    for b in list(plans):
        p = dict(plans[b])
        bm = 16 if b <= 16 else 32 if b <= 32 else 64 if b <= 64 else 128
        if kind == "safe":
            p = dict(mod.SAFE_PLAN)
        elif kind == "unfused":
            p["qkv"] = ("cublas",)
            p["o"] = ("skinny", (64, bm, 128, 2, 4, 2, 0, 0)) if bm <= 64 else ("cublas",)
            p["pooler"] = ("skinny", (64, bm, 128, 3, 4, 2, 1, 0)) if bm <= 64 else ("cublas",)
        elif kind == "fusedall":
            p["qkv"] = ("skinny", (64, min(bm, 64), 128, 3, 4, 2, 0, 0))
            p["o"] = ("skinny_fused", (64, min(bm, 64), 128, 2, 4, 2, 1, 0))
            p["unpooler"] = ("skinny", (64, min(bm, 64), 128, 2, 4, 2, 0, 0))
        elif kind == "nopdl":
            p["pdl"] = False
        elif kind in ("fb", "fbfa3", "fbunfused"):
            p["fuse_boundary"] = True
            if kind == "fbfa3":
                p["attn_sliding"] = p["attn_full"] = "fa3"
            if kind == "fbunfused" and bm <= 32:
                p["attn_sliding"] = p["attn_full"] = "fa3"
                p["o"] = ("skinny", (64, bm, 128, 2, 4, 2, 0, 0))
                p["pooler"] = ("skinny", (64, bm, 128, 3, 4, 2, 1, 0))
        elif kind == "k1all":
            p["attn_sliding"] = p["attn_full"] = "k1"
        elif kind == "fa3all":
            p["attn_sliding"] = p["attn_full"] = "fa3"
        elif kind in ("pfgate", "pfgate_cublas"):
            p["pf"] = 1024
            p["gate_side_sliding"] = p["gate_side_full"] = True
            if kind == "pfgate_cublas":
                p["qkv"] = ("cublas",)
        elif kind in ("pfall", "pfall2", "pfline", "noc1"):
            # round 2: every prefetch on (both unpooler fork points), C1 on/off
            p["pfa_s"] = p["pfa_f"] = 0.5
            p["pfw2"] = 1.0 if kind != "pfall2" else 0.5
            p["pfu"] = 1.0 if b <= 8 else 0.25
            p["pfu_at"] = 2 if kind == "pfall2" else 1
            p["pfline"] = 1 if kind == "pfline" else 0
            if kind == "noc1":
                p["c1_s"] = p["c1_f"] = False
                p["pfa_s"] = p["pfa_f"] = -1
                p["pfw2"] = p["pfu"] = 0
        elif kind.startswith("set:"):
            import ast
            for kv in kind[4:].split("+"):
                k_, v_ = kv.split("=", 1)
                p[k_] = ast.literal_eval(v_)
        elif kind.startswith("mkn"):
            p["mkn"] = mod.MKN_ALTS[int(kind[3:])]
        elif kind == "c1all":
            p["c1_s"] = p["c1_f"] = True
        plans[b] = p
    print("[override]", kind, "; ".join(f"{b}: {mod._fmt_plan(p)}" for b, p in sorted(plans.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--cases", default="small")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--plan", default="", help="override every bucket's plan: safe|unfused|fusedall|nopdl")
    args = ap.parse_args()

    named = {"tests": TESTS, "scored": SCORED, "nearby": NEARBY, "small": SMALL}
    texts = named.get(args.cases) or [c for c in args.cases.split(";") if c.strip()]
    mod = load_module(args.cand)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s")
    if args.plan:
        override_plans(mod, state, args.plan)
    ok_all = True
    for i, text in enumerate(texts):
        case = parse_case(text, args.seed + i)
        t0 = time.time()
        try:
            ok, msg = check(mod, state, case, weights)
            line = f"{'PASS' if ok else 'FAIL'} [{time.time() - t0:5.1f}s] {text}: {msg}"
            if ok and (args.graph or args.time):
                gok, gmsg, t = graph_check(mod, state, case, weights, args.time)
                ok = ok and gok
                line += f" | graph {'PASS' if gok else 'FAIL ' + gmsg}"
                if t is not None:
                    line += f" | {t[0]:.1f} us (local, n={t[1]})"
        except Exception as e:  # noqa: BLE001
            ok, line = False, f"ERROR {text}: {type(e).__name__}: {str(e)[:300]}"
        ok_all &= ok
        print(line, flush=True)
        torch.cuda.empty_cache()
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
