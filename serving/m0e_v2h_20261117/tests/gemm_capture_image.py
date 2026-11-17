#!/usr/bin/env python3
"""V2G T3c (DECISION_fable_t3.md 6), in the release image on the local GPU (tools/image_run.sh gpu): the tree's
models/muse_spark._row_shard_gemm captured in a CUDA graph and replayed.

Cases: pooler at 512 and 1,024 shard rows, unpooler at 512 (rank 0's shard of T = 8 x rows), real-valued data
(N(0, 1) inputs, N(0, 1/K) weights), in a plain torch.cuda.graph and in SGLang's BreakableCUDAGraphCapture. Three
inputs are loaded into the static shard buffer in turn and replayed twice each; every replay is compared with the eager
replicated rows at the process default flag (bf16_gemm_dispatch on all T rows, rows 0 .. rows-1), with T3's unchanged
bound (expected: bit-identical). The flag is at its default after capture and after the replays.
Control: the same capture of the plain dispatch (no flag write) must differ from the replicated rows on at least one
case; otherwise the line says "no power under capture" (the claim then rests on DECISION_fable_t3.md 4).
Report only: graph-replay time of the shard GEMM with and without the helper at 512, 1,024 and 2,048 rows (sm_120,
not the H200).
Prints GEMM_CAPTURE_IMAGE <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:700]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail != "" else ""), flush=True)


def ordinal(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -32768 - b, b)


def tally(out, full, ref):
    d = (ordinal(out) - ordinal(full)).abs()
    tiny = ref.abs() < 1e-3 * ref.pow(2).mean(1, keepdim=True).sqrt()
    e_o, e_f = (out.double() - ref).norm().item(), (full.double() - ref).norm().item()
    return {"differ": int((d > 0).sum()), "elements": d.numel(), "over_1ulp": int(((d > 1) & ~tiny).sum()),
            "ratio": e_o / e_f if e_f else (0.0 if e_o == 0 else float("inf"))}


def within(t):
    return t["over_1ulp"] == 0 and t["differ"] <= 0.01 * t["elements"] and t["ratio"] <= 1.25


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import sglang.srt.models.muse_spark as ms
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
        enable_breakable_cuda_graph,
    )

    dev = torch.device("cuda", 0)
    mm = torch.backends.cuda.matmul
    policy = lambda: (mm.allow_bf16_reduced_precision_reduction, mm.allow_bf16_reduced_precision_reduction_split_k)  # noqa: E731
    default = policy()  # V2G-R1: both fields
    gen = torch.Generator(device=dev).manual_seed(31)
    plain = lambda x, w: bf16_gemm_dispatch(x, w, None)  # noqa: E731
    rec = {"device": torch.cuda.get_device_name(dev), "default_flag": default, "cases": [], "timing_ms": {}}

    def capture(kind, fn, xs, w):
        torch.cuda.synchronize()
        fn(xs, w)  # warm-up (cuBLAS handle and workspace) outside the graph
        torch.cuda.synchronize()
        if kind == "torch":
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn(xs, w)
            return g, out
        g = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(cuda_graph=g, pool=torch.cuda.graph_pool_handle(), stream=torch.cuda.Stream(),
                                       barrier_fn=lambda: None):
            out = fn(xs, w)
        return g, out

    control_differs = False
    with enable_breakable_cuda_graph():
        for name, k, n, rows in (("pooler", 8192, 4096, 512), ("pooler", 8192, 4096, 1024), ("unpooler", 4096, 8192, 512)):
            w = (torch.randn((n, k), generator=gen, device=dev) / k ** 0.5).to(torch.bfloat16)
            wd = w.double()
            inputs = [torch.randn((8 * rows, k), generator=gen, device=dev).to(torch.bfloat16) for _ in range(3)]
            fulls = [bf16_gemm_dispatch(x, w, None)[:rows] for x in inputs]  # eager, process default flag
            refs = [x[:rows].double() @ wd.T for x in inputs]
            for kind in ("torch", "breakable"):
                for label, fn in (("helper", ms._row_shard_gemm), ("plain", plain)):
                    xs = inputs[0][:rows].clone()
                    g, out = capture(kind, fn, xs, w)
                    flag_after_capture = policy()
                    results = []
                    for i in (0, 1, 2, 0, 1, 2):
                        xs.copy_(inputs[i][:rows])
                        g.replay()
                        torch.cuda.synchronize()
                        results.append(tally(out, fulls[i], refs[i]))
                    flag_ok = flag_after_capture == default and policy() == default
                    ok = all(within(t) for t in results)
                    case = {"gemm": name, "rows": rows, "capture": kind, "fn": label, "flag_ok": flag_ok,
                            "max_differ": max(t["differ"] for t in results), "max_ratio": max(t["ratio"] for t in results)}
                    rec["cases"].append(case)
                    if label == "helper":
                        check(f"T3c {name} at {rows} rows, {kind} capture: 6 replays of _row_shard_gemm over 3 inputs "
                              f"within T3's bound against the eager replicated rows ({case['max_differ']} elements "
                              f"differ at most, ratio {case['max_ratio']:.3f}); flag at its default after capture and "
                              "replays", ok and flag_ok, case)
                    elif not ok:
                        control_differs = True
                    del g, out
                    torch.cuda.synchronize()
            del inputs, fulls, refs
            torch.cuda.empty_cache()
    check("T3c control: the plain dispatch captured the same way differs from the replicated rows on at least one case"
          + ("" if control_differs else " (no power under capture)"), control_differs,
          [c for c in rec["cases"] if c["fn"] == "plain"])

    # report only: replay time of the shard GEMM, helper against plain dispatch (sm_120, not the H200)
    for rows in (512, 1024, 2048):
        w = (torch.randn((4096, 8192), generator=gen, device=dev) / 8192 ** 0.5).to(torch.bfloat16)
        xs = torch.randn((rows, 8192), generator=gen, device=dev).to(torch.bfloat16)
        for label, fn in (("helper", ms._row_shard_gemm), ("plain", plain)):
            g, out = capture("torch", fn, xs, w)
            for _ in range(5):
                g.replay()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(50):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            rec["timing_ms"][f"pooler {rows} rows {label}"] = s.elapsed_time(e) / 50
            del g, out
    print("GEMM_CAPTURE_IMAGE REPORT timing (sm_120, not the H200) " + json.dumps(rec["timing_ms"]))
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"GEMM_CAPTURE_IMAGE {n_ok}/{len(RESULTS)} OK  {rec['device']}")
    rec["results"] = RESULTS
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
