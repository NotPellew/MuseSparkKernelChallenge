#!/usr/bin/env python3
"""H200 probe for prefill hypothesis H1 / test T1 (dev/research/hypotheses_prefill_layer.md section 5): is quack's
`gemm_w4a16(wformat="nvfp4")` (TMA + RS-wgmma, NVFP4 decoded to BF16 in registers, SM90) fast enough per expert to
be worth a fused W4A16 grouped MoE kernel for the prefill buckets (T = 753 first)? Measurement only: no submission
imports this, no kernel is written here; it calls the library that ships in the judge image (quack 0.6.5).

Per expert shape (G1 = w13: N 8192 x K 4096; G2 = w2: N 4096 x K 4096; random weights quantized with quack's own
reference NVFP4 quantizer, so no layout mapping of the judge's tensors is needed for a throughput answer):
  - correctness at M=128 vs dequant_nvfp4_reference(q, sf) in FP32 (rel. Frobenius error; NVFP4 decode is exact in
    BF16, so the error is the BF16 output rounding only);
  - CUDA-graph replays with a 512 MB L2 flush before each replay, event time minus an empty graph, median of --reps,
    at M in --ms (most decisive first: T=753 is mostly M <= 64 experts plus one ~550-token expert);
  - cuBLAS BF16 F.linear on the dequantized weight at the same M (upper-bound reference, same graph timing);
  - first-call wall time (CuTe-DSL JIT compile) and how many subprocesses that compile spawned (the rules forbid
    processes in a submission; Triton's ptxas is the accepted precedent, so this is information, not a verdict).
Grouped estimate (sum of per-expert graph times minus 2.5 us launch per extra expert and GEMM) for synthetic
judge-like routings: T=753 -> 1 expert x 557 + 13 x 64 tokens; T=3012 -> 2229 + 15 x 223; T=16384 -> 15155 + 14 x 1083
(top expert 40/40/50 %, 1.85 local routes per token; research fallback numbers).

VERDICT (thresholds from the research doc): H1_GO if G1 reaches >= 600 TF at some M >= 1024 AND the T=753 estimate is
<= 350 us AND G1 at M=64 streams >= 3.3 TB/s of weight bytes; H1_NO_GO if G1 < 450 TF at every M >= 1024 measured OR
the T=753 estimate > 500 us; else H1_UNDECIDED (INCOMPLETE if the budget ran out first). Output: one line per
measurement, `METRIC ...`, `METRICS_JSON {...}`. Exit 0 also when quack is missing (quack=0 is the answer).

usage: python quack_w4_probe.py [--ms 64,512,1024,4096,128,16384,2048,256] [--reps 15] [--budget 110]
Written 2026-10-24 by the plan-integration step; NOT runnable on the dev box (quack is not installed there): the
first rental run is also its smoke test, every stage is guarded and prints what failed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import traceback

G_SHAPES = {"G1": (8192, 4096), "G2": (4096, 4096)}  # (N, K) per expert: w13 [2*D_EXPERT, D_EXPERT], w2 [D, D]
ROUTINGS = {"753": [557] + [64] * 13, "3012": [2229] + [223] * 15, "16384": [15155] + [1083] * 14}
LAUNCH_US = 2.5


class _CountingPopen(subprocess.Popen):
    count = 0
    argv0 = []

    def __init__(self, *a, **kw):
        _CountingPopen.count += 1
        args = a[0] if a else kw.get("args")
        _CountingPopen.argv0.append(str(args[0] if isinstance(args, (list, tuple)) else args)[:80])
        super().__init__(*a, **kw)


def wbytes(n: int, k: int) -> int:
    return n * k // 2 + n * k // 16  # e2m1 nibbles + one e4m3 scale per 16 (global scale: 4 B, ignored)


def interp(points: dict, m: int):
    """Piecewise-linear t(M) through the measured points (linear extrapolation from the two nearest at the ends)."""
    xs = sorted(points)
    if not xs:
        return None
    if len(xs) == 1:
        return points[xs[0]] * max(1.0, m / xs[0])
    if m <= xs[0]:
        return points[xs[0]]  # below the smallest M: memory-bound, flat
    for a, b in zip(xs, xs[1:]):
        if a <= m <= b:
            return points[a] + (points[b] - points[a]) * (m - a) / (b - a)
    a, b = xs[-2], xs[-1]
    return points[b] + (points[b] - points[a]) * (m - b) / (b - a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="64,512,1024,4096,128,16384,2048,256")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--budget", type=float, default=110.0, help="seconds for the timing loop (JIT included)")
    a = ap.parse_args()
    t_start = time.time()
    out = {"quack": 0}

    def finish(rc=0):
        out["probe_s"] = round(time.time() - t_start, 1)
        keys = ("quack", "quack_version", "api", "rel_err_g1", "rel_err_g2", "graph_ok", "spawned", "tf_g1_best_m1024up",
                "tf_g1_m1024", "tf_g1_m4096", "tf_g2_m1024", "bw_g1_m64", "bw_g2_m64", "est753_us", "est3012_us",
                "est16384_us", "cublas_est753_us", "verdict", "probe_s")
        print("METRIC " + " ".join(f"{k}={str(out[k]).replace(' ', '_')}" for k in keys if k in out), flush=True)
        print("METRICS_JSON " + json.dumps(out, default=str), flush=True)
        return rc

    try:
        import torch
    except Exception as e:  # noqa: BLE001
        out["err"] = f"torch: {e}"
        return finish()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        out["err"] = "needs an sm_90 GPU (quack's W4 path is SM90/SM120)"
        print(out["err"])
        return finish()
    try:
        import quack
        out["quack"] = 1
        out["quack_version"] = getattr(quack, "__version__", "?")
        print(f"quack {out['quack_version']} at {getattr(quack, '__file__', '?')}", flush=True)
    except Exception as e:  # noqa: BLE001
        out["err"] = f"import quack: {type(e).__name__}: {str(e)[:300]}"
        print(out["err"])
        out["verdict"] = "NO_QUACK"
        return finish()
    try:
        from quack.gemm_w4 import gemm_w4a16, prepare_w4_weight
        try:
            from quack.blockscaled.nvfp4_utils import dequant_nvfp4_reference, quantize_nvfp4_reference
        except Exception:  # noqa: BLE001
            from quack.operand_transform.formats import decode_format
            _f = decode_format("nvfp4")
            quantize_nvfp4_reference, dequant_nvfp4_reference = _f.quantize_reference, _f.dequant_reference
        out["api"] = 1
        import inspect
        print(f"gemm_w4a16{inspect.signature(gemm_w4a16)}", flush=True)
    except Exception as e:  # noqa: BLE001
        out["api"] = 0
        out["err"] = f"quack W4 API: {type(e).__name__}: {str(e)[:300]}"
        print(out["err"])
        out["verdict"] = "NO_API"
        return finish()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    flush_buf = torch.empty(512 << 20, dtype=torch.uint8, device=dev).view(torch.int64)
    flush_buf.zero_()

    def gtime(fn):
        """median event time of a CUDA-graph replay of fn() after a 512 MB read flush (us), or None."""
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for _ in range(a.reps):
            flush_buf.sum()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        del g
        return statistics.median(ts)

    empty_x = torch.zeros(1, device=dev)
    t_empty = gtime(lambda: empty_x.add_(1))
    print(f"empty graph {t_empty:.2f} us (subtracted)", flush=True)

    weights = {}
    try:
        for gname, (n, k) in G_SHAPES.items():
            w = torch.randn(n, k, device=dev) * 0.02
            q, sf = quantize_nvfp4_reference(w)
            blob, sfb = prepare_w4_weight(q, sf, "nvfp4")
            wref = dequant_nvfp4_reference(q, sf).float()
            weights[gname] = (blob, sfb, wref, wref.to(torch.bfloat16).contiguous())
            del w
    except Exception as e:  # noqa: BLE001
        out["err"] = f"prepare: {type(e).__name__}: {str(e)[:300]}"
        traceback.print_exc()
        out["verdict"] = "PREPARE_FAILED"
        return finish()

    # correctness + first compile (subprocess count) at M=128
    out["graph_ok"] = 1
    for gname, (n, k) in G_SHAPES.items():
        blob, sfb, wref, _ = weights[gname]
        x = (torch.randn(128, k, device=dev)).to(torch.bfloat16)
        real_popen = subprocess.Popen
        subprocess.Popen = _CountingPopen
        t0 = time.time()
        try:
            y = gemm_w4a16(x, blob, sfb, wformat="nvfp4")
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            subprocess.Popen = real_popen
            out["err"] = f"{gname} first call: {type(e).__name__}: {str(e)[:300]}"
            traceback.print_exc()
            out["verdict"] = "CALL_FAILED"
            return finish()
        finally:
            subprocess.Popen = real_popen
        ref = x.float() @ wref.t()
        rel = float((y[:, :n].float() - ref).norm() / ref.norm().clamp(min=1e-12))
        out[f"rel_err_{gname.lower()}"] = round(rel, 6)
        out[f"compile_s_{gname.lower()}"] = round(time.time() - t0, 1)
        print(f"{gname} M=128 first call {time.time() - t0:.1f}s (JIT), rel err {rel:.2e}, subprocesses so far "
              f"{_CountingPopen.count} {sorted(set(_CountingPopen.argv0))[:4]}", flush=True)
    out["spawned"] = _CountingPopen.count

    meas = {g: {} for g in G_SHAPES}
    cub = {g: {} for g in G_SHAPES}
    deadline = t_start + a.budget + 30  # + the setup above
    for m in [int(s) for s in a.ms.split(",") if s]:
        for gname, (n, k) in G_SHAPES.items():
            if time.time() > deadline:
                print(f"budget hit before {gname} M={m}", flush=True)
                out["budget_hit"] = 1
                continue
            blob, sfb, _, wbf = weights[gname]
            x = (torch.randn(m, k, device=dev) * 0.5).to(torch.bfloat16)
            t0 = time.time()
            try:
                tq = gtime(lambda: gemm_w4a16(x, blob, sfb, wformat="nvfp4")) - t_empty
            except Exception as e:  # noqa: BLE001
                out["graph_ok"] = 0
                print(f"{gname} M={m}: quack graph timing failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            wall = time.time() - t0
            tc = gtime(lambda: torch.nn.functional.linear(x, wbf)) - t_empty
            meas[gname][m], cub[gname][m] = tq, tc
            fl = 2.0 * m * n * k
            print(f"{gname} M={m}: quack {tq:.1f} us {fl / tq / 1e6:.0f} TF {wbytes(n, k) / tq / 1e6:.2f} TB/s(w) | "
                  f"cuBLAS bf16 {tc:.1f} us {fl / tc / 1e6:.0f} TF | wall {wall:.1f}s", flush=True)

    def tf(g, m):
        n, k = G_SHAPES[g]
        t = meas[g].get(m)
        return round(2.0 * m * n * k / t / 1e6, 1) if t else None

    def bw(g, m):
        n, k = G_SHAPES[g]
        t = meas[g].get(m)
        return round(wbytes(n, k) / t / 1e6, 3) if t else None

    out.update(tf_g1_m1024=tf("G1", 1024), tf_g1_m4096=tf("G1", 4096), tf_g2_m1024=tf("G2", 1024),
               bw_g1_m64=bw("G1", 64), bw_g2_m64=bw("G2", 64), us=meas, cublas_us=cub)
    big = [tf("G1", m) for m in meas["G1"] if m >= 1024]
    out["tf_g1_best_m1024up"] = max(big) if big else None
    for tname, counts in ROUTINGS.items():
        est = cest = 0.0
        ok = True
        for g in G_SHAPES:
            for src, acc in ((meas[g], "q"), (cub[g], "c")):
                vals = [interp(src, c) for c in counts]
                if any(v is None for v in vals):
                    ok = False
                    continue
                s = sum(vals) - LAUNCH_US * (len(counts) - 1)
                if acc == "q":
                    est += s
                else:
                    cest += s
        if ok:
            out[f"est{tname}_us"] = round(est, 1)
            out[f"cublas_est{tname}_us"] = round(cest, 1)
            print(f"grouped estimate T={tname}: quack G1+G2 {est:.0f} us (cuBLAS bf16 on dequantized weights {cest:.0f} "
                  f"us); routing {counts[0]} + {len(counts) - 1} x {counts[1]}", flush=True)
    e753, t_big, b64 = out.get("est753_us"), out.get("tf_g1_best_m1024up"), out.get("bw_g1_m64")
    if t_big is not None and e753 is not None and t_big >= 600 and e753 <= 350 and (b64 or 0) >= 3.3:
        out["verdict"] = "H1_GO"
    elif (t_big is not None and t_big < 450) or (e753 is not None and e753 > 500):
        out["verdict"] = "H1_NO_GO"
    elif t_big is None or e753 is None or b64 is None:
        out["verdict"] = "INCOMPLETE"
    else:
        out["verdict"] = "H1_UNDECIDED"
    print(f"VERDICT {out['verdict']} (G1 best TF at M>=1024 {t_big}, T=753 estimate {e753} us, G1 M=64 {b64} TB/s; "
          "GO needs >= 600 TF, <= 350 us, >= 3.3 TB/s)", flush=True)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
