#!/usr/bin/env python3
"""FT-1 GPU driver (box). One process = one problem, a set of sides (the files under test, optionally SGLang's baseline),
a set of scored shapes. Graphs are captured as the judge does (replica_core: warm-up on a side stream, one capture per
shape and side, the judge's case seed from the board run's okc profile).

  ft1_drv.py time --problem decode [--sides board,cand,sglang] [--shapes 0,1,..] [--reps 100] [--check] --out F.json
      P1 clean timing. Per round: judge-like gate (300 us spin) -> READ-ONLY 512 MB L2 flush (replica_core.Timer, a triton
      read kernel; never a write) -> event -> replay -> event; the sides interleave with the order rotating every round
      (paired rounds). Replay overhead (2 x one - two, the judge's replay_overhead) measured once per process. --check: one
      reference check per shape and side (fresh inputs copied in first). Routing of each side's output is counted (local
      routes / distinct local experts) for floor_actual. No profiler. The shape's wall-clock window is logged for the
      nvidia-smi log (P4).
  ft1_drv.py prof --problem decode [--sides ..] [--shapes ..] [--iters 24] [--range single|per] --plan PLAN.json
      Replays for a profiler. Segment = (shape, side): a begin marker kernel `_ft1_marker` (grid = code), then iters x
      (flush, replay), then an end marker. --range single: no profiler API calls (nsys traces the whole process; the
      markers delimit segments, the flush kernels delimit replays). --range per: every marker and every replay inside its own
      cudaProfilerStart / Stop (ncu --profile-from-start off); the flush stays OUTSIDE the range.
Sides: 'board' = the BOARD.json pin, 'cand' = the extra candidate (decode: stack10), 'sglang' = problems/<p>/baseline.py.
Prints FT1_DRV OK at the end (the job script greps it).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))          # h200/ (replica_core)
import ft1_common as C  # noqa: E402

BEGIN, END = 1, 4097      # marker codes: begin = 1 + seg, end = 4097 + seg (grid x of the marker kernel)


def log(*a):
    print(f"[ft1 {time.strftime('%H:%M:%S')}]", *a, flush=True)


def marker_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _ft1_marker(x_ptr):
        tl.store(x_ptr + tl.program_id(0) * 0, tl.program_id(0))
    return _ft1_marker


def find_ids(out, T):
    """the [T, 8] int32 expert ids in a decode output (None if absent)"""
    import torch
    seq = out if isinstance(out, (list, tuple)) else [out]
    for t in seq:
        if torch.is_tensor(t) and t.dtype == torch.int32 and t.dim() == 2 and t.shape == (T, 8):
            return t
    return None


def routing_stats(pkey, case, data, out):
    """this input's local routes and distinct local experts (floor_actual)"""
    import torch
    if pkey == "moe":
        ids = data["topk_ids"].long()
        local = ids[(ids >= 0) & (ids < 32)]   # ep8, rank busiest: experts 0..31 are this GPU's (reference.LOCAL)
        return {"routes": int(local.numel()), "distinct": int(torch.unique(local).numel()), "src": "input topk_ids"}
    if pkey == "decode":
        T = int(case["batch"]) * int(case.get("q_len", 1))
        ids = find_ids(out, T)
        if ids is None:
            return None
        ls = int(data["local_start"].item()) if torch.is_tensor(data["local_start"]) else int(data["local_start"])
        loc = (ids.long() - ls) % 256
        loc = loc[loc < 32]
        return {"routes": int(loc.numel()), "distinct": int(torch.unique(loc).numel()), "src": "output expert ids"}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "prof"])
    ap.add_argument("--problem", required=True, choices=list(C.PROBLEMS))
    ap.add_argument("--sides", default="board,cand")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--reps", type=int, default=C.P1_REPS)
    ap.add_argument("--iters", type=int, default=C.NSYS_REPS)
    ap.add_argument("--range", choices=["single", "per"], default="single")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    pkey = a.problem
    # PC test hook only: FT1_SUBST="board=problems/x/submission.py,cand=..." swaps a side's file (pins skipped for it);
    # FT1_SHAPES="0,3" limits the shapes. The box queue lines never set either (README).
    subst = dict(x.split("=", 1) for x in os.environ.get("FT1_SUBST", "").split(",") if "=" in x)
    if os.environ.get("FT1_SHAPES"):
        a.shapes = os.environ["FT1_SHAPES"]
    bad = [] if subst else C.check_files(pkey)
    if bad:
        log("FT1_DRV FAILED: file pins", bad)
        sys.exit(1)
    import torch
    import replica_core as rc

    cases = C.judge_cases(pkey)
    idxs = [c["idx"] for c in cases] if a.shapes == "all" else [int(x) for x in a.shapes.split(",")]
    env = rc.gpu_env()
    prob = rc.Problem(C.PROBLEMS[pkey][0], small_weights=env["mem_gb"] < 40)
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    fl = {f["role"]: f for f in C.files(pkey)}
    want = [s for s in a.sides.split(",") if s]
    sides = []
    for s in want:
        if s in subst:
            path, label, mod = C.REPO / subst[s], f"SUBST:{Path(subst[s]).name}", f"ft1_{s}"
        elif s == "sglang":
            path, label = C.REPO / C.PROBLEMS[pkey][1] / "baseline.py", "sglang"
            mod = "baseline"
        elif s in fl:
            path, label, mod = C.REPO / fl[s]["path"], fl[s]["label"], f"ft1_{s}"
        else:
            log(f"side {s} not defined for {pkey}: skipped")
            continue
        t0 = time.time()
        side = rc.Side(mod, path, mod, prob, weights,
                       rc.sandbox_dir(f"okc_ft1_{s}_"), clone_weights=len(want) > 1)
        log(f"side {s} = {label} {C.md5(path)[:8]} import+prepare {time.time() - t0:.1f} s (prepare {side.prepare_s:.1f} s)")
        sides.append((s, label, path, side))
    timer = rc.Timer(flush_mb=512, gate_us=300.0 if a.mode == "time" else 0.0, kind="read")
    res = {"problem": pkey, "mode": a.mode, "tag": a.tag, "gpu": env, "start": time.time(), "subst": subst,
           "sides": {s: {"label": lab, "path": str(Path(p).relative_to(C.REPO)), "md5": C.md5(p)} for s, lab, p, _ in sides},
           "shapes": {}}
    if a.mode == "time":
        res["overhead"] = timer.overhead(reps=30)
        log(f"replay overhead {json.dumps({k: round(v) for k, v in res['overhead'].items()})} ns")
    mk = marker_kernel() if a.mode == "prof" else None
    mbuf = torch.zeros(1, dtype=torch.int32, device="cuda")
    cudart = torch.cuda.cudart()
    plan = []
    seg = 0

    def mark(code):
        if a.range == "per":
            torch.cuda.synchronize()
            cudart.cudaProfilerStart()
        mk[(code,)](mbuf)
        if a.range == "per":
            torch.cuda.synchronize()
            cudart.cudaProfilerStop()

    for i in idxs:
        c = cases[i]
        case = {k: v for k, v in c.items() if k not in ("idx",) and not k.startswith("_")}
        lab = rc.case_label(case)
        seed = c.get("_judge_seed", rc.stable_seed(lab))
        data = prob.make_input(case, seed, weights)
        T = int(case.get("batch", case.get("bs", 1))) * int(case.get("q_len", 1))
        caps = []
        for s, label, p, side in sides:
            static = rc.clone_data(data)
            g, out = rc.capture(lambda: side.call(static), warmup=3)
            caps.append((s, label, side, static, g, out))
        row = {"idx": i, "tag": C.shape_tag(c), "text": c["_text"], "seed": seed, "T": T, "sides": {}}
        for s, label, side, static, g, out in caps:   # one replay on fresh inputs: check + routing of what ran
            rc.copy_inplace(static, data)
            timer.flush()
            g.replay()
            torch.cuda.synchronize()
            d = {"routing": routing_stats(pkey, c, data, out)}
            if a.check:
                ok, msg = prob.check(data, out, static, weights)
                d["check"] = {"ok": ok, "msg": msg[:200]}
                if not ok:
                    log(f"FT1_REF_FAIL {s} {row['tag']}: {msg[:160]}")
            row["sides"][s] = d
        if a.mode == "time":
            for _ in range(3):
                for _, _, _, _, g, _ in caps:
                    timer.time_graph(g)
            runs = {s: [] for s, *_ in caps}
            w0 = time.time()
            for r in range(a.reps):
                n = len(caps)
                for j in range(n):
                    s, _, _, _, g, _ = caps[(r + j) % n]
                    runs[s].append(timer.time_graph(g) / 1e3)
            row["wall"] = [w0, time.time()]
            ov = res["overhead"]["overhead_ns"] / 1e3
            for s, v in runs.items():
                q = sorted(v)
                row["sides"][s].update(runs_us=[round(x, 3) for x in v], median_us=statistics.median(v),
                                       p10_us=q[len(q) // 10], p90_us=q[(9 * len(q)) // 10],
                                       median_minus_ov_us=statistics.median(v) - ov)
            if "board" in runs and "cand" in runs:
                dd = [x - y for x, y in zip(runs["cand"], runs["board"])]
                row["paired_cand_minus_board_us"] = statistics.median(dd)
            log(f"{row['tag']:6s} " + " ".join(f"{s} {row['sides'][s]['median_us']:8.2f}" for s in runs)
                + (f"  cand-board {row['paired_cand_minus_board_us']:+.2f} us" if "paired_cand_minus_board_us" in row else ""))
        else:
            for s, label, side, static, g, out in caps:
                plan.append({"seg": seg, "begin": BEGIN + seg, "end": END + seg, "side": s, "label": label,
                             "idx": i, "tag": row["tag"], "T": T, "iters": a.iters})
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"ft1_{s}_{row['tag']}")
                mark(BEGIN + seg)
                for it in range(a.iters):
                    timer.flush()
                    if a.range == "per":
                        torch.cuda.synchronize()
                        cudart.cudaProfilerStart()
                    g.replay()
                    if a.range == "per":
                        torch.cuda.synchronize()
                        cudart.cudaProfilerStop()
                mark(END + seg)
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                seg += 1
            log(f"{row['tag']:6s} profiled {len(caps)} side(s) x {a.iters} replays")
        res["shapes"][str(i)] = row
        del caps
        torch.cuda.empty_cache()
    res["end"] = time.time()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    if a.plan:
        Path(a.plan).parent.mkdir(parents=True, exist_ok=True)
        Path(a.plan).write_text(json.dumps({"problem": pkey, "range": a.range, "segments": plan,
                                            "sides": res["sides"]}, indent=1))
    fails = [(i, s) for i, r in res["shapes"].items() for s, d in r["sides"].items()
             if d.get("check") and not d["check"]["ok"]]
    log("FT1_DRV OK" if not fails else f"FT1_DRV REF FAILS {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
