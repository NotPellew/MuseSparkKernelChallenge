#!/usr/bin/env python3
"""E4 - what a memset / memcpy *node* costs inside a replayed CUDA graph (decode + MoE buffer clears).

Hypothesis
  Clearing/zeroing a buffer with a separate graph node (`cudaMemsetAsync`), a DtoD copy node
  (`cudaMemcpyAsync`), or a stand-alone clear kernel costs a fixed dispatch (1-2 us) plus the byte
  cost. If that fixed part is real, folding the clear into the producer kernel (or replacing a clear
  kernel with a memset node) is worth ~1-2 us per cleared buffer per call.

Measured (judge-style, exactly like h200/vjeux_cmp/cmp.py)
  256 MB cold-L2 flush by read + 300 us spin gate before every replay, event median of --reps
  replays, minus the measured replay overhead (2*one - two), via h200/replica_core.Timer.
  * methods: cudart memset node, cudart memcpy node (DtoD), PyTorch `copy_` (its own DtoD path),
    `fill_(0)` kernel, a Triton zero kernel, and a no-op graph (floor);
  * sizes 1 KiB .. 4 MiB - the range our decode/MoE kernels clear;
  * N = 1/2/4 nodes of the same kind in one graph, for the per-node slope;
  * the node type each method actually produced, read back from a CUPTI trace (a driver may lower
    `cudaMemsetAsync` to a `memset32` kernel; then it is a kernel, not a memset node).

Decision this informs
  * clear node / clear kernel of the sizes we use costs >= ~1.5 us  -> fold the clear into the
    producer kernel (E9-style fusion) and replace clear kernels with memset nodes;
  * every method <= ~0.5 us                                          -> node choice is not a lever,
    drop it from the fusion round.

usage: python3 h200/spec/e4-graph-memset-nodes/e4_graph_nodes.py [--quick] [--out DIR] [--reps N]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import statistics
import sys
import time
from pathlib import Path

H200 = Path(__file__).resolve().parents[2]
REPO = H200.parent
sys.path.insert(0, str(H200))

SIZES = (1 << 10, 4 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20)
QUICK_SIZES = (4 << 10, 64 << 10, 1 << 20)
NODE_SIZES = (4 << 10, 1 << 20)  # where the per-node slope matters: a decode clear and an MoE-scale clear
NODES = (1, 2, 4)


# --------------------------------------------------------------------------------------------- raw CUDA
class Raw:
    """The three stream calls PyTorch does not wrap: memset, DtoD memcpy (both capturable)."""

    def __init__(self):
        self.lib = None
        name = ctypes.util.find_library("cudart")
        for cand in ([name] if name else []) + [str(p) for p in sorted(Path("/usr/local").glob("cuda*/lib64/libcudart.so*"))]:
            try:
                lib = ctypes.CDLL(cand)
            except OSError:
                continue
            lib.cudaMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
            lib.cudaMemsetAsync.restype = ctypes.c_int
            lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_int, ctypes.c_void_p]
            lib.cudaMemcpyAsync.restype = ctypes.c_int
            self.lib, self.path = lib, cand
            break
        self.err = None if self.lib else "libcudart not found (ctypes)"

    def _stream(self):
        import torch
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def memset(self, ptr: int, nbytes: int) -> None:
        rc = self.lib.cudaMemsetAsync(ctypes.c_void_p(ptr), 0, nbytes, self._stream())
        if rc != 0:
            raise RuntimeError(f"cudaMemsetAsync rc={rc}")

    def memcpy(self, dst: int, src: int, nbytes: int) -> None:
        # cudaMemcpyDeviceToDevice == 3
        rc = self.lib.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), nbytes, 3, self._stream())
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync rc={rc}")


# --------------------------------------------------------------------------------------------- methods
def build_methods(raw: Raw):
    """name -> callable(dst_list, src, nbytes) issuing the work of one graph on the capture stream."""
    import torch

    def memset(dsts, src, n):
        for d in dsts:
            raw.memset(d.data_ptr(), n)

    def memcpy(dsts, src, n):
        for d in dsts:
            raw.memcpy(d.data_ptr(), src.data_ptr(), n)

    def torch_copy(dsts, src, n):
        for d in dsts:
            d.copy_(src[:n], non_blocking=True)  # slice: same bytes as the raw-pointer memcpy

    def fill_kernel(dsts, src, n):
        for d in dsts:
            d.fill_(0)

    methods = {"memset_node": memset, "memcpy_node": memcpy, "torch_copy": torch_copy,
               "torch_fill_kernel": fill_kernel}
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _zero_kernel(p, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            tl.store(p + offs, tl.zeros([BLOCK], dtype=tl.uint8), mask=offs < n)

        BLOCK = 2048

        def triton_zero(dsts, src, n):
            for d in dsts:
                _zero_kernel[(triton.cdiv(n, BLOCK),)](d, n, BLOCK=BLOCK, num_warps=4)

        methods["triton_zero_kernel"] = triton_zero
    except Exception as e:  # noqa: BLE001 — triton missing: still a useful table without it
        print(f"[e4] triton zero kernel unavailable: {type(e).__name__}: {e}", flush=True)
    return methods


def capture(torch, fn, warmup=2):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_burst(timer, g, torch, per_burst: int = 64, repeats: int = 7) -> dict:
    """Per-replay cost of `per_burst` back-to-back replays inside one event pair (warm L2, no gate).

    CUDA-event deltas on some drivers are quantized at ~2 us, which is the size of the thing E4
    measures. Amortizing 64 replays per event pair divides that quantization by 64; the number is a
    steady-state (warm-L2) cost, so it is compared method-to-method, never quoted as the judge's time.
    """
    vals = []
    for _ in range(repeats):
        timer.flush()
        timer.start.record()
        for _ in range(per_burst):
            g.replay()
        timer.end.record()
        timer.end.synchronize()
        vals.append(timer.start.elapsed_time(timer.end) * 1e3 / per_burst)
    return {"us_burst": round(statistics.median(vals), 3),
            "sd_burst": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 3)}


def node_types(torch, g, out_json: Path) -> dict:
    """One replay under CUPTI: which device-side node kinds the graph really contains."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out_json))
    cats: dict[str, int] = {}
    us: dict[str, float] = {}
    for e in json.loads(out_json.read_text()).get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat in ("kernel", "gpu_memset", "gpu_memcpy"):
            key = f"{cat}:{(e.get('name') or '?')[:60]}"
            cats[key] = cats.get(key, 0) + 1
            us[key] = us.get(key, 0.0) + float(e.get("dur") or 0.0)
    return {"nodes": cats, "gpu_us": {k: round(v, 3) for k, v in us.items()}}


# --------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="3 sizes, 8 reps (a smoke test, not a measurement)")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--flush-mb", type=int, default=256)
    ap.add_argument("--gate-us", type=float, default=300.0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent.parent / "results/spec/e4-graph-memset-nodes"))
    args = ap.parse_args(argv)

    import torch
    import replica_core as rc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = rc.gpu_env()
    sizes = QUICK_SIZES if args.quick else SIZES
    reps = 8 if args.quick else args.reps
    trace_dir = out / "traces"
    trace_dir.mkdir(exist_ok=True)

    raw = Raw()
    if raw.err:
        print(f"[e4] cudart unavailable ({raw.err}) -> memset/memcpy node rows will be skipped", flush=True)
    methods = build_methods(raw)
    if raw.err:
        methods.pop("memset_node", None)
        methods.pop("memcpy_node", None)

    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=args.gate_us, order="gate_flush", kind="read")
    ovd = timer.overhead(30)
    ov = ovd["overhead_ns"] / 1e3
    print(f"[e4] {env['gpu']} ({env['sms']} SMs, cc {env['cc']}) torch {env['torch']} "
          f"flush {args.flush_mb} MB + {args.gate_us:.0f} us gate, {reps} reps, overhead {ov:.2f} us\n", flush=True)

    doc = {"gpu": env, "cudart": raw.err or raw.path, "reps": reps, "quick": bool(args.quick),
           "timer": {"flush_mb": args.flush_mb, "gate_us": args.gate_us, "order": "gate_flush",
                     "kind": "read", "overhead_us": round(ov, 3), **ovd},
           "sizes": list(sizes), "rows": [], "nodes": [], "generated": time.strftime("%Y-%m-%d %H:%M:%S")}
    src = torch.empty(max(sizes), dtype=torch.uint8, device="cuda")

    # --- 1. one node per graph, method x size
    for size in sizes:
        dst = torch.empty(size, dtype=torch.uint8, device="cuda")
        for name, fn in methods.items():
            try:
                g = capture(torch, lambda fn=fn, dst=dst, size=size: fn([dst], src, size))
                g.replay()
                torch.cuda.synchronize()
                nt = node_types(torch, g, trace_dir / f"{name}_{size}.json")
                runs = [timer.time_graph(g) for _ in range(reps)]
                med = statistics.median(runs)
                burst = time_burst(timer, g, torch, per_burst=16 if args.quick else 64)
                row = {"method": name, "size_bytes": size, "nodes": 1,
                       "raw_median_us": round(med / 1e3, 3), "us": round((med - ovd["overhead_ns"]) / 1e3, 3),
                       "min_us": round((min(runs) - ovd["overhead_ns"]) / 1e3, 3),
                       "sd_us": round((statistics.stdev(runs) if len(runs) > 1 else 0.0) / 1e3, 3),
                       **burst, "node_kinds": nt["nodes"], "gpu_us": nt["gpu_us"]}
                doc["rows"].append(row)
                print(f"[e4] {name:<20} {size / 1024:8.1f} KiB  raw {row['raw_median_us']:7.3f} us  "
                      f"net {row['us']:8.3f}  burst/replay {row['us_burst']:7.3f} (sd {row['sd_burst']:5.3f})  "
                      f"nodes: {', '.join(sorted(nt['nodes']))}", flush=True)
            except Exception as e:  # noqa: BLE001
                doc["rows"].append({"method": name, "size_bytes": size, "status": "failed",
                                    "error": f"{type(e).__name__}: {e}"})
                print(f"[e4] {name:<20} {size / 1024:8.1f} KiB  FAILED {type(e).__name__}: {e}", flush=True)
        del dst
    # --- 2. N nodes of the same kind (per-node slope)
    for size in NODE_SIZES:
        dsts = [torch.empty(size, dtype=torch.uint8, device="cuda") for _ in range(max(NODES))]
        for name in ("memset_node", "memcpy_node", "torch_copy", "triton_zero_kernel", "torch_fill_kernel"):
            fn = methods.get(name)
            if fn is None:
                continue
            for n in NODES:
                try:
                    g = capture(torch, lambda n=n, fn=fn, size=size: fn(dsts[:n], src, size))
                    g.replay()
                    torch.cuda.synchronize()
                    runs = [timer.time_graph(g) for _ in range(reps)]
                    med = statistics.median(runs)
                    burst = time_burst(timer, g, torch, per_burst=16 if args.quick else 64)
                    row = {"method": name, "size_bytes": size, "nodes": n,
                           "raw_median_us": round(med / 1e3, 3),
                           "us": round((med - ovd["overhead_ns"]) / 1e3, 3),
                           "sd_us": round((statistics.stdev(runs) if len(runs) > 1 else 0.0) / 1e3, 3),
                           **burst}
                    doc["nodes"].append(row)
                    print(f"[e4] {name:<20} {size / 1024:8.1f} KiB  x{n} nodes  net {row['us']:7.3f}  "
                          f"burst/replay {row['us_burst']:7.3f} (sd {row['sd_burst']:5.3f})", flush=True)
                except Exception as e:  # noqa: BLE001
                    doc["nodes"].append({"method": name, "size_bytes": size, "nodes": n,
                                         "status": "failed", "error": f"{type(e).__name__}: {e}"})
        del dsts

    # --- 3. the floor: a graph with no work at all
    try:
        g = capture(torch, lambda: None, warmup=1)
        runs = [timer.time_graph(g) for _ in range(reps)]
        floor = round((statistics.median(runs) - ovd["overhead_ns"]) / 1e3, 3)
    except Exception:  # noqa: BLE001 — an empty capture is illegal on some drivers
        buf = torch.zeros(1, device="cuda")
        g = capture(torch, lambda: buf.add_(1.0))
        runs = [timer.time_graph(g) for _ in range(reps)]
        floor = round((statistics.median(runs) - ovd["overhead_ns"]) / 1e3, 3)
        doc["floor_note"] = "empty capture refused; floor is one 1-element add kernel"
    doc["floor_us"] = floor
    print(f"\n[e4] replay floor (empty graph): {floor:.3f} us  "
          f"(a net below the floor means the graph is cheaper than the measured replay overhead)\n", flush=True)

    for r in doc["rows"]:
        if r.get("status") != "failed":
            r["above_floor_us"] = round(r["us"] - floor, 3)

    # --- verdicts that the plan reads
    best = {}
    for r in doc["rows"]:
        if r.get("status") == "failed":
            continue
        key = r["size_bytes"]
        if key not in best or r["us"] < best[key]["us"]:
            best[key] = r
    doc["best_by_size"] = {str(k): {"method": v["method"], "us": v["us"]} for k, v in sorted(best.items())}
    slopes = {}
    for name in ("memset_node", "memcpy_node", "torch_copy", "triton_zero_kernel", "torch_fill_kernel"):
        for size in NODE_SIZES:
            pts = sorted((r["nodes"], r["us_burst"]) for r in doc["nodes"]
                         if r.get("method") == name and r["size_bytes"] == size and r.get("status") != "failed")
            if len(pts) >= 2:
                slopes[f"{name}@{size}"] = round((pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0]), 3)
    doc["per_node_us"] = slopes
    print("[e4] per-node cost (burst slope over N=1..4, us/node):")
    for k, v in slopes.items():
        print(f"[e4]   {k:<34} {v:7.3f}")
    print("\n[e4] burst cost per (method, size) - the fine-resolution comparison:")
    for size in sizes:
        cells = []
        for name in methods:
            r = next((x for x in doc["rows"] if x.get("method") == name and x["size_bytes"] == size
                      and x.get("status") != "failed"), None)
            cells.append(f"{name}={r['us_burst']:.2f}" if r else f"{name}=--")
        print(f"[e4]   {size / 1024:8.1f} KiB  " + "  ".join(cells))
    print("\n[e4] best method per size (net us; delta vs the empty-graph floor):")
    for k, v in sorted(doc["best_by_size"].items()):
        print(f"[e4]   {int(k) / 1024:8.1f} KiB  {v['method']:<20} {v['us']:8.3f} us  "
              f"(+{v['us'] - floor:7.3f} over floor)")
    # marginal byte cost of each method: (largest size - smallest size) / bytes
    print("\n[e4] marginal cost of the bytes (us/KiB over the size range):")
    for name in methods:
        pts = sorted((r["size_bytes"], r["us_burst"]) for r in doc["rows"]
                     if r.get("method") == name and r.get("status") != "failed")
        if len(pts) >= 2 and pts[-1][0] > pts[0][0]:
            d_us = pts[-1][1] - pts[0][1]
            d_kib = (pts[-1][0] - pts[0][0]) / 1024
            print(f"[e4]   {name:<20} {d_us / d_kib:8.3f} us/KiB  ({d_us:7.3f} us over {d_kib:9.1f} KiB)")

    (out / "e4_nodes.json").write_text(json.dumps(doc, indent=1, default=str))
    print(f"\n[e4] wrote {out / 'e4_nodes.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
