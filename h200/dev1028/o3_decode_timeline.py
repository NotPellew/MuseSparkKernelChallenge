"""O3 -- decode chain timeline: one nsys capture of all scored shapes, one CUDA graph per shape.

DEV_SESSION O3: "decode chain nsys timeline under graph replay, cold L2, all 12 scored shapes:
per-kernel start/end, idle gaps between links, PDL overlap, HBM throughput per stage".

Why one process: the board's prepare() is ~170-210 s, so every shape is captured and replayed in
the same process. Each shape gets
  * a marker kernel (grid = shape index + 1) so o3_nsys_parse.py can split the trace even if the
    flush kernel is inlined, and
  * an NVTX range (`o3 shape <i> <label>`) for eyeballing in the GUI,
then `--reps` judge-like replays through replica_core.Timer: gate (spin) -> L2 flush -> replay.
The flush kernel is the second, redundant delimiter: every replay starts with exactly one.

The .sh runs nsys with --cuda-graph-trace=node, exports the cuda_gpu_trace CSV and calls
o3_nsys_parse.py, which prints the per-shape span/busy/idle/overlap table, the inter-link gaps and
the one-line DECISION. This file only produces the trace, the replay timings and the manifest.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dev_common as dc  # noqa: E402

import replica_core as rc  # noqa: E402

CAND = "h200/candidates/decode_layer/round13/cand_o10k_cz_frozen.py"
PROBLEM = "problems/decode_layer"


def marker_kernel():
    """A triton kernel named `dev1028_marker`; its grid is the shape index + 1 (traced by nsys)."""
    import triton
    import triton.language as tl

    @triton.jit
    def dev1028_marker(x_ptr, v):
        pid = tl.program_id(0)
        tl.store(x_ptr + pid, v)

    return dev1028_marker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=CAND)
    ap.add_argument("--reps", type=int, default=5, help="judge-like cold-L2 replays per shape")
    ap.add_argument("--shapes", default="all", help="'all' or comma-separated scored indices")
    ap.add_argument("--check", default="0", help="comma-separated shape indices to run the full check on")
    ap.add_argument("--tag", default="o3", help="output stem (the .sh names the nsys report after it)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = dc.out_dir("o3")
    if args.dry_run:
        dc.log(f"[dry-run] problem {PROBLEM} candidate {args.cand}")
        dc.log(f"[dry-run] one process, one CUDA graph per scored shape, {args.reps} cold-L2 replays each,")
        dc.log("[dry-run] marker kernel grid=index+1 + NVTX range per shape; nsys --cuda-graph-trace=node")
        dc.log("[dry-run] exit before importing the candidate / generating weights")
        return 0

    import torch

    run = dc.Run(PROBLEM, args.cand)
    timer = rc.Timer()
    mk = marker_kernel()
    mbuf = torch.zeros(32, dtype=torch.int32, device="cuda")
    scored = run.scored()
    idxs = list(range(len(scored))) if args.shapes == "all" else [int(s) for s in args.shapes.split(",")]
    check = {int(s) for s in args.check.split(",") if s != ""}
    t_start = time.time()
    manifest = []
    # the .sh uses --capture-range=cudaProfilerApi so only this loop is traced (prepare is 170-210 s of noise)
    if __import__("os").environ.get("OKC_DEV1028_NSYS") == "1":
        torch.cuda.synchronize()
        torch.cuda.profiler.start()

    for i in idxs:
        case = scored[i]
        label = rc.case_label(case)
        seed = rc.stable_seed(label)
        t0 = time.time()
        d = run.prob.make_input(case, seed, run.weights)
        static = rc.clone_data(d)
        g, o = rc.capture(lambda: run.side.call(static))
        inp_s = time.time() - t0
        ok, msg = True, "skipped"
        if i in check:
            ok, msg = run.check(d, o, static)
        # marker: grid = i + 1 -> the parser recovers the shape index from GrdX
        mk[(i + 1,)](mbuf, i)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"o3 shape {i} {label}")
        vals = [timer.time_graph(g) / 1e3 for _ in range(args.reps)]
        torch.cuda.nvtx.range_pop()
        med = statistics.median(vals)
        manifest.append({"index": i, "label": label, "seed": seed, "reps": args.reps,
                         "median_us": round(med, 3), "min_us": round(min(vals), 3),
                         "max_us": round(max(vals), 3), "check": bool(ok), "msg": msg[:200],
                         "input_s": round(inp_s, 2)})
        dc.log(f"[{i:2d}] {label:62s} {med:8.2f} us (min {min(vals):7.2f}) "
               f"check={'ok' if ok else 'FAIL'} prepare {run.side.prepare_s:.0f}s")

    if __import__("os").environ.get("OKC_DEV1028_NSYS") == "1":
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    dc.write_json(out / f"{args.tag}_manifest.json", {"problem": PROBLEM, "cand": str(run.cand),
                                                      "env": run.env, "prepare_s": round(run.side.prepare_s, 1),
                                                      "reps": args.reps, "shapes": manifest,
                                                      "elapsed_s": round(time.time() - t_start, 1)})
    print("\n" + dc.table(
        [[m["index"], m["label"][:58], f"{m['median_us']:.2f}", f"{m['min_us']:.2f}",
          "ok" if m["check"] else ("skip" if m["msg"] == "skipped" else "FAIL")] for m in manifest],
        ["i", "shape", "median us", "min us", "check"], aligns="llrrl"), flush=True)
    bad = [m["index"] for m in manifest if not m["check"] and m["msg"] != "skipped"]
    print(f"[o3] {len(manifest)} shapes, {args.reps} replays each, prepare {run.side.prepare_s:.0f}s, "
          f"total {time.time() - t_start:.0f}s, manifest {dc.rel(out / (args.tag + '_manifest.json'))}"
          + (f", CHECKS FAILED at {bad}" if bad else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
