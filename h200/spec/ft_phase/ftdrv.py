#!/usr/bin/env python3
"""FT driver: ONE process walks the judge's scored shapes of one problem for one candidate file (one prepare()).

  python3 ftdrv.py --problem bf16|attention|moe|decode|prefill --cand FILE --mode MODE --out DIR [--tag T]
         [--shapes all|0,3,5|label-substring,...] [--reps N] [--warm W] [--flush-mb 512] [--fresh 2]
         [--resume] [--seed-off 0]

MODE
  list   print the shapes (index, label, weight, TASK floor), no GPU
  warm   per shape: input, 3 eager calls, capture, 3 replays (cold JIT / compile happens here, not in a profiled run)
  time   P1: judge-like clean timing. Per rep: fresh input copied into the graph's static buffers (untimed) ->
         gate spin -> READ-ONLY L2 flush (torch.sum over a >= 256 MB buffer, never a write) -> event -> graph replay ->
         event. No profiler. Writes <out>/time_<tag>.jsonl (one line per shape, flushed: resumable with --resume).
  nsys   same loop for a P2 trace, with three marker kernels per iteration (gate spin, start marker, end marker;
         all torch.cuda._sleep -> "spin_kernel") so ftlib.cut_replays can cut the replays out of the node trace.
         cudaProfilerStart once after setup, Stop at the end. Writes <out>/nsys_<tag>.schedule.json (order, warm, reps).
  ncu    P3 / phase pass: per shape cudaProfilerStart -> one marker kernel -> ONE graph replay -> Stop, so under
         `ncu --profile-from-start off --graph-profiling node` every kernel node is its own result and the marker
         (spin_kernel) delimits the shapes. Writes <out>/ncu_<tag>.schedule.json.

Not a candidate, not a submission: measurement only. The reference is imported here (tooling), never by the candidate.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "h200"))
sys.path.insert(0, str(HERE))

import ftlib  # noqa: E402
import replica_core as rc  # noqa: E402


def pick_shapes(prob, spec: str) -> list[int]:
    cases = prob.scored()
    if spec in ("all", ""):
        return list(range(len(cases)))
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.append(int(tok))
        else:
            hit = [i for i, c in enumerate(cases) if tok in rc.case_label(c)]
            if not hit:
                raise SystemExit(f"no scored shape matches {tok!r}")
            out += hit
    return sorted(set(out))


class FtTimer:
    """Gate -> read-only flush -> events. Own implementation on purpose: no Triton flush kernel (a second
    kernel family in the trace) and no write flush (the GPU MODE style `add_` / `fill_` leaves dirty L2 lines)."""

    def __init__(self, flush_mb: int, gate_us: float = 300.0):
        import torch
        self.torch = torch
        self.buf = torch.ones(flush_mb * (1 << 20) // 4, dtype=torch.float32, device="cuda")
        self.sink = torch.zeros((), dtype=torch.float32, device="cuda")
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.flush()
        torch.cuda._sleep(1000)
        torch.cuda.synchronize()
        best = None
        for _ in range(3):
            self.start.record()
            torch.cuda._sleep(1_000_000)
            self.end.record()
            self.end.synchronize()
            us = self.start.elapsed_time(self.end) * 1e3
            best = us if best is None else min(best, us)
        self.cycles_per_us = 1_000_000 / max(best, 1e-3)
        self.gate_cycles = int(gate_us * self.cycles_per_us)

    def flush(self):
        self.torch.sum(self.buf, dim=0, out=self.sink)       # READ-ONLY: 1 read pass over the buffer

    def once(self, g, markers: bool = False) -> float:
        """One cold-L2 replay, event-timed (ns). markers=True adds the start / end spin markers (nsys / ncu cutting)."""
        torch = self.torch
        torch.cuda._sleep(self.gate_cycles)                  # marker 1 (gate): the host queues everything behind it
        self.flush()
        if markers:
            torch.cuda._sleep(1)                             # marker 2: replay starts after this kernel
        self.start.record()
        g.replay()
        self.end.record()
        if markers:
            torch.cuda._sleep(1)                             # marker 3: replay ended before this kernel
        self.end.synchronize()
        return self.start.elapsed_time(self.end) * 1e6

    def separator(self, n: int = 6):
        """n back-to-back spin kernels (never adjacent otherwise): ftlib.split_segments cuts the trace into shapes here."""
        for _ in range(n):
            self.torch.cuda._sleep(1)

    def overhead(self, reps: int = 30) -> dict:
        torch = self.torch
        buf = torch.zeros(1, device="cuda")
        g1, _ = rc.capture(lambda: buf.add_(1.0), warmup=1)

        def two():
            buf.add_(1.0)
            buf.add_(1.0)
        g2, _ = rc.capture(two, warmup=1)
        a, b = [], []
        for _ in range(2):
            self.once(g1)
            self.once(g2)
        for i in range(reps):
            if i % 2 == 0:
                a.append(self.once(g1)); b.append(self.once(g2))
            else:
                b.append(self.once(g2)); a.append(self.once(g1))
        one, two_ = statistics.median(a), statistics.median(b)
        return {"one_ns": one, "two_ns": two_, "overhead_ns": 2 * one - two_}


def route_of(side, case) -> str | None:
    """The kernel route the candidate's own prepare() picked (bf16 keeps state['table']); else None."""
    st = getattr(side, "state", None)
    try:
        if isinstance(st, dict) and "table" in st:
            layer = case.get("layer")
            m = case.get("m")
            tab = st["table"]
            bucket = next((b for b in sorted({k[1] for k in tab if k[0] == layer}) if m <= b), None)
            return f"{layer} bucket {bucket}: {tab.get((layer, bucket))}"
    except Exception:  # noqa: BLE001
        return None
    return None


def floors_of(prob, case, fields):
    """(TASK floor us, reference-formula floor us or None, prefill component floors or None)."""
    task = (prob.sol_ns(case) or float("nan")) / 1e3
    kw = prob.kwargs(case)
    ref_us = comp = None
    try:
        ref_us = float(prob.ref.speed_of_light_ns(**kw, **(fields or {}), hw=rc.JUDGE_HW)) / 1e3
    except Exception:  # noqa: BLE001
        pass
    if prob.name == "muse_prefill_layer":
        try:
            c = ftlib.prefill_components(prob.ref, **kw, **(fields or {}))
            comp = {g: ftlib.sol_us(b, f) for g, (b, f) in c.items()}
            comp["_bytes"] = sum(b for b, _ in c.values())
            comp["_flops"] = sum(f for _, f in c.values())
        except Exception:  # noqa: BLE001
            comp = None
    return task, ref_us, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--mode", required=True, choices=["list", "warm", "time", "nsys", "ncu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="p")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--warm", type=int, default=3, help="untimed warmup iterations per shape (nsys: dropped in the analysis)")
    ap.add_argument("--flush-mb", type=int, default=512)
    ap.add_argument("--fresh", type=int, default=2, help="distinct fresh inputs cycled through the static buffers")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--small-weights", default="auto", choices=["auto", "yes", "no"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.mode == "list":
        pdir, _, name = rc.resolve_problem(args.problem)
        for i, c in enumerate(rc.parse_task(pdir)["scored"]):
            print(f"{i:2d}  w{c['weight']:<4d} floor {c['_floor_us']:>9.1f} us  {rc.case_label(c)}")
        return 0

    import torch
    path = Path(args.cand).resolve()
    env = rc.gpu_env()
    small = args.small_weights == "yes" or (args.small_weights == "auto" and env["mem_gb"] < 40)
    prob = rc.Problem(args.problem, small_weights=small)
    idxs = pick_shapes(prob, args.shapes)
    cases = prob.scored()
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    t0 = time.time()
    modname = "submission"
    side = rc.Side(modname, path, modname, prob, weights, rc.sandbox_dir("okc_ft_"), clone_weights=False)
    print(f"[ftdrv] {prob.name} {path.name} md5-file ok; import {side.import_s:.1f}s prepare {side.prepare_s:.1f}s "
          f"mode={args.mode} shapes={idxs} gpu={env.get('gpu')} mem={env.get('mem_gb')}", flush=True)
    timer = FtTimer(args.flush_mb)
    ov = timer.overhead() if args.mode in ("time", "nsys") else {}
    sm_mhz = None
    try:
        import subprocess
        sm_mhz = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    meta = {"problem": prob.name, "cand": str(path), "gpu": env, "prepare_s": side.prepare_s, "overhead": ov,
            "mode": args.mode, "flush_mb": args.flush_mb, "smi_clocks_at_start": sm_mhz,
            "route_table": {f"{k[0]}:{k[1]}": str(v) for k, v in (side.state.get("table", {}) if isinstance(side.state, dict) else {}).items()}
            if isinstance(getattr(side, "state", None), dict) else {}}
    (out / f"meta_{args.mode}_{args.tag}.json").write_text(json.dumps(meta, indent=1, default=str))
    done = set()
    jl = out / f"time_{args.tag}.jsonl"
    if args.mode == "time" and args.resume and jl.exists():
        for ln in jl.read_text().splitlines():
            try:
                done.add(json.loads(ln)["index"])
            except Exception:  # noqa: BLE001
                pass
    cudart = torch.cuda.cudart()
    sched = []
    if args.mode in ("nsys",):
        cudart.cudaProfilerStart()
    for idx in idxs:
        case = cases[idx]
        lab = rc.case_label(case)
        if idx in done:
            print(f"[ftdrv] shape {idx} done earlier (resume): {lab}", flush=True)
            continue
        ts = time.time()
        prof_open = False
        try:
            seed0 = rc.stable_seed(lab)
            fields = prob._fields(case, seed0, weights) if prob.case_fields is not None else {}
            d0 = prob.make_input(case, seed0, weights, fields)
            pool = [d0] + [prob.make_input(case, seed0 + 13 * r, weights, fields) for r in range(1, max(1, args.fresh))]
            static = rc.clone_data(d0)
            for _ in range(3):
                side.call(static)
            torch.cuda.synchronize()
            g, _out = rc.capture(lambda: side.call(static))
            if args.mode == "warm":
                for _ in range(3):
                    g.replay()
                torch.cuda.synchronize()
                print(f"[ftdrv] warm {idx} {lab}: ok {time.time() - ts:.1f}s", flush=True)
                del g, static, pool, d0
                torch.cuda.empty_cache()
                continue
            task_us, ref_us, comp = floors_of(prob, case, fields)
            if args.mode == "ncu":
                prof_open = True
                cudart.cudaProfilerStart()
                torch.cuda._sleep(1)             # marker: delimits this shape in the ncu result list
                g.replay()
                torch.cuda.synchronize()
                cudart.cudaProfilerStop()
                prof_open = False
                sched.append({"index": idx, "label": lab, "weight": case.get("weight"), "task_floor_us": task_us,
                              "ref_floor_us": ref_us})
                print(f"[ftdrv] ncu {idx} {lab}: replay done {time.time() - ts:.1f}s", flush=True)
                del g, static, pool, d0
                torch.cuda.empty_cache()
                continue
            markers = args.mode == "nsys"
            n_it = args.reps + (args.warm if markers else 0)
            if not markers:
                for _ in range(args.warm):
                    timer.once(g)
            runs = []
            for r in range(n_it):
                rc.copy_inplace(static, pool[r % len(pool)])
                runs.append(timer.once(g, markers=markers))
            if markers:
                timer.separator()
                sched.append({"index": idx, "label": lab, "weight": case.get("weight"), "load": case.get("load"), "warm": args.warm,
                              "reps": args.reps, "task_floor_us": task_us, "ref_floor_us": ref_us,
                              "component_floor_us": comp, "route": route_of(side, case)})
            else:
                us = [x / 1e3 for x in runs]
                rec = {"index": idx, "label": lab, "weight": case.get("weight"), "load": case.get("load"), "n": len(us),
                       "p10_us": ftlib.q(us, 10), "p50_us": ftlib.med(us), "p90_us": ftlib.q(us, 90),
                       "min_us": min(us), "runs_us": us, "task_floor_us": task_us, "ref_floor_us": ref_us,
                       "component_floor_us": comp, "route": route_of(side, case), "overhead_ns": ov.get("overhead_ns")}
                with open(jl, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(f"[ftdrv] time {idx} {lab}: p50 {rec['p50_us']:.2f} us (p10 {rec['p10_us']:.2f} p90 {rec['p90_us']:.2f}) "
                      f"floor {task_us:.1f} {time.time() - ts:.1f}s", flush=True)
            del g, static, pool, d0
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            if args.mode == "ncu" and prof_open:         # the marker kernel was launched: the shape keeps its slot in the result list
                with __import__("contextlib").suppress(Exception):
                    torch.cuda.synchronize()
                    cudart.cudaProfilerStop()
                sched.append({"index": idx, "label": lab, "weight": case.get("weight"), "failed": True})
            if args.mode == "nsys":                      # keep the schedule aligned with the trace: the shape still gets its separator
                timer.separator()
                sched.append({"index": idx, "label": lab, "weight": case.get("weight"), "load": case.get("load"), "warm": args.warm,
                              "reps": args.reps, "failed": True})
            print(f"[ftdrv] SHAPE FAILED {idx} {lab}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            traceback.print_exc()
            with open(out / f"errors_{args.mode}_{args.tag}.txt", "a") as fh:
                fh.write(f"{idx}\t{lab}\t{type(e).__name__}: {str(e)[:300]}\n")
            if "illegal memory" in str(e) or "CUDA error" in str(e):
                print("[ftdrv] sticky CUDA error: stopping", flush=True)
                break
    if args.mode == "nsys":
        torch.cuda.synchronize()
        cudart.cudaProfilerStop()
        (out / f"nsys_{args.tag}.schedule.json").write_text(json.dumps({"overhead": ov, "shapes": sched}, indent=1, default=str))
    if args.mode == "ncu":
        (out / f"ncu_{args.tag}.schedule.json").write_text(json.dumps({"shapes": sched}, indent=1, default=str))
    print(f"[ftdrv] done {args.mode} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
