#!/usr/bin/env python3
"""Judge replica: run a problem's tests, then time every scored shape for a candidate AND SGLang's baseline the
way the okc judge does (see replica_core.py for the exact methodology), print an okc-style table and JSON.

usage (repo root; locally always through dev/gpurun):
  python h200/judge_replica.py <candidate.py> [--problem bf16|attention|moe|decode|prefill|<dir>]
      [--shapes 0,3,7 | --shapes-re 'layer=router'] [--shape 'm 4, layer o' ...] [--nearby | --nearby-only]
      [--reps N] [--no-tests] [--tests-only] [--keep-going]
      [--no-baseline]            reuse cached SGLang timings from an earlier run on this machine (unpaired)
      [--vs incumbent.py]        time against another candidate instead of SGLang (paired)
      [--compare auto|<okc profile .json/.txt>|'glob1;glob2']   judge numbers to compare with; also the
                                 stand-in SGLang time per shape when baseline.py cannot run (no sglang)
      [--check ends|all|first|none] [--fast-fields] [--no-fields-cache] [--kernels] [--cold-cache]
      [--flush-mb 512] [--flush-kind read|write] [--gate-us 300] [--order gate_flush|flush_gate]
      [--json out.json] [--out DIR]

Last stdout line: `REPLICA_SUMMARY {json}` (run_all.py parses it). replica.json is rewritten after the tests and
after every shape (status "partial"), so a killed run keeps what it measured; SIGTERM prints a partial summary.
Exit code: 0 ok, 1 tests/checks failed, 2 setup/import error, 4 a shape crashed, 5 interrupted (SIGTERM).
(3 is reserved for "tool missing / blocked", which run_all records as skipped.)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import signal
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replica_core as rc  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate")
    ap.add_argument("--problem", default=None, help="track / problem name / dir (default: from the file's first line)")
    ap.add_argument("--shapes", default=None, help="comma-separated indices into the scored list")
    ap.add_argument("--shapes-re", default=None, help="regex on okc case labels, e.g. 'layer=router' or 'load=decode 1 '")
    ap.add_argument("--shape", action="append", default=[], help="extra ad-hoc shape in TASK.md syntax (weight 1)")
    ap.add_argument("--nearby", action="store_true", help="also time the nearby shapes (reported separately)")
    ap.add_argument("--nearby-only", action="store_true")
    ap.add_argument("--reps", type=int, default=None, help="repetitions per shape (default: the judge's)")
    ap.add_argument("--max-reps", type=int, default=None, help="cap the judge's repetition count")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--tests-only", action="store_true")
    ap.add_argument("--tests-eager-only", action="store_true", help="skip the graph replay part of each test")
    ap.add_argument("--keep-going", action="store_true", help="time even if a test fails")
    ap.add_argument("--no-baseline", action="store_true", help="use cached SGLang timings (unpaired)")
    ap.add_argument("--baseline", default=None, help="baseline file (default <problem>/baseline.py)")
    ap.add_argument("--vs", default=None, help="time against this incumbent instead of SGLang")
    ap.add_argument("--baseline-cache", default=None)
    ap.add_argument("--compare", default=None, help="auto | okc profile path | ';'-separated globs")
    ap.add_argument("--check", default="ends", choices=["ends", "all", "first", "none"],
                    help="which timed repetitions get checked (the judge checks every one)")
    ap.add_argument("--fast-fields", action="store_true",
                    help="decode/prefill: case_fields (busiest expert range) of the FIRST input for every repetition "
                         "(NOT judge-like: later inputs then route to a random range, i.e. less MoE work). The "
                         "default computes them per input like the judge, through an on-disk cache")
    ap.add_argument("--no-fields-cache", action="store_true", help="recompute case_fields every time")
    ap.add_argument("--flush-mb", type=int, default=512)
    ap.add_argument("--flush-kind", default="read", choices=["read", "write"],
                    help="read a buffer > L2 (the judge, default) or fill_ it (GPU MODE eval.py; sensitivity only)")
    ap.add_argument("--gate-us", type=float, default=300.0)
    ap.add_argument("--overhead-reps", type=int, default=30)
    ap.add_argument("--order", default="gate_flush", choices=["gate_flush", "flush_gate"],
                    help="spin gate then L2 flush right before the replay (default), or flush then gate")
    ap.add_argument("--small-weights", default="auto", choices=["auto", "yes", "no"],
                    help="moe: 32-expert weight bank (auto: GPUs < 40 GB)")
    ap.add_argument("--router-seed", type=int, default=None)
    ap.add_argument("--kernels", action="store_true", help="per-shape kernel table (torch.profiler, one replay)")
    ap.add_argument("--cold-cache", action="store_true", help="fresh Triton / torch-extension caches (judge-like compile)")
    ap.add_argument("--no-sandbox", action="store_true", help="import the candidate in place (default: copied alone)")
    ap.add_argument("--clone-weights", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--json", default=None)
    ap.add_argument("--out", default=None, help="dir for replica.json (+ kernel tables)")
    ap.add_argument("--label", default=None)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ helpers
def select_cases(prob: rc.Problem, args) -> list[dict]:
    cases = [] if args.nearby_only else prob.scored()
    if args.shapes:
        idx = [int(i) for i in args.shapes.split(",") if i.strip()]
        cases = [cases[i] for i in idx]
    if args.shapes_re:
        rx = re.compile(args.shapes_re)
        cases = [c for c in cases if rx.search(rc.case_label(c))]
    for i, s in enumerate(args.shape):
        c = rc.parse_shape(s)
        c.setdefault("load", f"adhoc {i}")
        c.setdefault("weight", 1)
        cases.append(c)
    if args.nearby or args.nearby_only:
        cases += prob.nearby()
    return cases


def want_check(policy: str, r: int, reps: int) -> bool:
    return {"all": True, "first": r == 0, "ends": r in (0, reps - 1), "none": False}[policy]


def timer_settings(args) -> dict:
    return {"flush_mb": args.flush_mb, "flush_kind": args.flush_kind, "gate_us": args.gate_us, "order": args.order}


DEFAULT_TIMER = {"flush_mb": 512, "flush_kind": "read", "gate_us": 300.0, "order": "gate_flush"}


def cache_path(args, prob: rc.Problem, baseline_file: Path, gpu: str) -> Path:
    """SGLang timing cache: one file per problem x GPU x baseline.py hash x timer settings (a flush/gate/order
    sensitivity run must never overwrite the default-settings timings that later --no-baseline runs reuse)."""
    import hashlib
    h = hashlib.sha256(baseline_file.read_bytes()).hexdigest()[:8] if baseline_file.exists() else "nofile"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", gpu).strip("_")
    d = Path(args.baseline_cache) if args.baseline_cache else Path(
        os.environ.get("OKC_BASELINE_CACHE", rc.H200_DIR / "results" / "baseline_cache"))
    ts = timer_settings(args)
    tag = "" if ts == DEFAULT_TIMER else "__" + "_".join(f"{k}{v}" for k, v in ts.items() if DEFAULT_TIMER[k] != v)
    return d / f"{prob.name}__{slug}__{h}{tag}.json"


def read_cache(p: Path) -> dict:
    with contextlib.suppress(Exception):
        return json.loads(p.read_text())
    return {}


def write_cache(p: Path, updates: dict):
    """Merge; an entry with fewer repetitions never replaces one with more (quick --reps runs stay out)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = read_cache(p)
    for k, v in updates.items():
        if k in cur and int(cur[k].get("reps") or 0) > int(v.get("reps") or 0):
            continue
        cur[k] = v
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    tmp.replace(p)


def kernel_table(torch, g, timer, reps: int = 3) -> list[tuple[str, float, int]]:
    """(kernel, us per replay, calls per replay) for one graph, cold L2, via torch.profiler (CUPTI, no root)."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            timer.flush()
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
    agg: dict[str, list] = {}
    flush_name = "_replica_flush"
    for e in prof.profiler.kineto_results.events():
        if e.device_type() != torch.autograd.DeviceType.CUDA or e.duration_ns() <= 0:
            continue
        n = e.name()
        if flush_name in n or "reduce_kernel" in n and timer.kern is False:
            continue
        a = agg.setdefault(n, [0.0, 0])
        a[0] += e.duration_ns() / 1e3
        a[1] += 1
    rows = [(n, v[0] / reps, round(v[1] / reps)) for n, v in agg.items()]
    rows.sort(key=lambda r: -r[1])
    return rows


def fmt_kernel_table(rows) -> str:
    tot = sum(r[1] for r in rows) or 1.0
    lines = [f"{'kernel':<64} {'GPU time':>9}  share  calls"]
    for n, us, calls in rows[:12]:
        lines.append(f"{n[:61] + ('...' if len(n) > 61 else ''):<64} {us:7.1f} µs {100 * us / tot:5.1f}% {calls:6d}")
    lines.append(f"{'total':<64} {tot:7.1f} µs")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ phases
def run_tests(torch, prob, cand, weights, args) -> list[dict]:
    results = []
    for i, case in enumerate(prob.tests()):
        spec = ", ".join(f"{k} {v}" for k, v in case.items())
        seed = rc.stable_seed("test " + spec)
        t0 = time.time()
        res = {"index": i, "spec": spec, "ok": False}
        d = pristine = static = d2 = p2 = g = out = gout = None
        try:
            d = prob.make_input(case, seed, weights)
            pristine = rc.clone_data(d)
            out = cand.call(d)
            torch.cuda.synchronize()
            ok, msg = prob.check(pristine, out, d, weights)
            res.update(ok=ok, eager=msg)
            if ok and not args.tests_eager_only:
                d2 = prob.make_input(case, seed + 13, weights)
                p2 = rc.clone_data(d2)
                static = rc.clone_data(pristine)
                g, gout = rc.capture(lambda: cand.call(static), warmup=1)
                rc.copy_inplace(static, d2)
                g.replay()
                torch.cuda.synchronize()
                ok, msg = prob.check(p2, gout, static, weights)
                res.update(ok=ok, graph=msg)
        except Exception as e:  # noqa: BLE001
            res.update(ok=False, error=rc.fmt_exc(e))
        res["s"] = round(time.time() - t0, 2)
        status = "PASS" if res["ok"] else "FAIL"
        detail = res.get("error") or res.get("graph") or res.get("eager", "")
        log(f"  test {i:2d} {status} [{res['s']:5.1f}s] {spec}: {detail[:220]}")
        results.append(res)
        del d, pristine, static, d2, p2, g, out, gout
        gc.collect()
        torch.cuda.empty_cache()
        if "illegal memory access" in str(res.get("error", "")) or "CUDA error" in str(res.get("error", "")):
            log("  sticky CUDA error: stopping tests")
            break
    return results


def time_shape(torch, idx, case, prob, cand, ref_side, timer, weights, args, cached: dict | None,
               standin: dict | None) -> dict:
    lab = rc.case_label(case)
    reps = args.reps or prob.repeats(case)
    if args.max_reps:
        reps = min(reps, args.max_reps)
    reps = max(2, reps + (reps % 2))
    seed0 = rc.stable_seed(lab)
    res = {"index": idx, "case": {k: v for k, v in case.items() if not k.startswith("_")}, "label": lab,
           "status": "pass", "reps": reps, "sol_ns": prob.sol_ns(case)}
    t0 = time.time()
    fields = prob.input_fields(case, seed0, weights) if args.fast_fields else None
    d0 = prob.make_input(case, seed0, weights, fields)
    res["input_mb"] = round(rc.nbytes(d0) / 2 ** 20, 1)
    so = rc.clone_data(d0)
    g_o, out_o = rc.capture(lambda: cand.call(so))
    sb = g_b = out_b = None
    if ref_side is not None:
        sb = rc.clone_data(d0)
        g_b, out_b = rc.capture(lambda: ref_side.call(sb))
    ovd = timer.overhead(args.overhead_reps)
    ov = ovd["overhead_ns"]
    o_runs, b_runs, checks = [], [], []
    for r in range(reps):
        d = d0 if r == 0 else prob.make_input(case, seed0 + 13 * r, weights, fields)
        rc.copy_inplace(so, d)
        if sb is not None:
            rc.copy_inplace(sb, d)
        order = ("o", "b") if r % 2 == 0 else ("b", "o")
        for side in order:
            if side == "o":
                o_runs.append(timer.time_graph(g_o))
            elif g_b is not None:
                b_runs.append(timer.time_graph(g_b))
        if want_check(args.check, r, reps):
            ok, msg = prob.check(d, out_o, so, weights)
            checks.append({"rep": r, "ok": ok, "msg": msg[:200]})
            if not ok:
                res["status"] = "fail"
        if r:
            del d
    res["checks"] = checks
    res["replay_overhead"] = ovd
    res["runs_ns"] = o_runs
    mode = "paired"
    if g_b is not None:
        res["baseline_runs_ns"] = b_runs
        st = rc.shape_stats(o_runs, b_runs, ov, paired=True)
    elif cached is not None:
        mode = "cached"
        st = rc.shape_stats(o_runs, cached["runs_ns"], ov, paired=False)
        # cached SGLang time uses the overhead measured with it
        st["baseline_ns"] = statistics.median(cached["runs_ns"]) - cached["overhead_ns"]
        st["speedup"] = st["baseline_ns"] / st["ours_net_ns"] if st["ours_net_ns"] > 0 else float("nan")
        st["median_ns"] = st["ours_net_ns"]
        res["_base_runs"] = cached["runs_ns"]
        res["_base_ov"] = cached["overhead_ns"]
    elif standin is not None and standin.get("sglang_ns"):
        mode = "standin"
        st = rc.shape_stats(o_runs, None, ov, paired=False)
        st["baseline_ns"] = standin["sglang_ns"]
        st["speedup"] = standin["sglang_ns"] / st["ours_net_ns"] if st["ours_net_ns"] > 0 else float("nan")
        st["median_ns"] = st["ours_net_ns"]
    else:
        mode = "none"
        st = rc.shape_stats(o_runs, None, ov, paired=False)
    res.update(st)
    res["baseline_mode"] = mode
    res["_ours_runs"] = o_runs
    res["_ov"] = ov
    if args.kernels:
        with contextlib.suppress(Exception):
            res["kernels"] = kernel_table(torch, g_o, timer)
            if g_b is not None:
                res["baseline_kernels"] = kernel_table(torch, g_b, timer)
    res["wall_s"] = round(time.time() - t0, 2)
    del g_o, g_b, out_o, out_b, so, sb, d0
    gc.collect()
    torch.cuda.empty_cache()
    return res


def print_table(shapes, compare, title):
    log(f"\n{title} (µs; SGLang column: {', '.join(sorted({s.get('baseline_mode', '?') for s in shapes}))})")
    head = f"{'case':<60} {'sglang':>10} {'yours':>10} {'speedup':>8} {'sol':>9}"
    if compare:
        head += f" | {'judge_sgl':>9} {'judge_you':>9} {'judge_x':>8} {'d_you%':>7} {'d_sgl%':>7}"
    log(head)
    for s in shapes:
        sgl = s.get("baseline_ns")
        yours = s.get("median_ns") if sgl else s.get("ours_net_ns")
        sp = s.get("speedup")
        sol = s.get("sol_ns")
        line = (f"{s['label'][:60]:<60} {sgl / 1e3 if sgl else float('nan'):>10.2f} {yours / 1e3:>10.2f} "
                f"{(f'{sp:.3f}x' if sp else '   -   '):>8} {sol / 1e3 if sol else float('nan'):>9.2f}")
        if s["status"] != "pass":
            line += f"  [{s['status'].upper()}]"
        j = (compare or {}).get("shapes", {}).get(s["label"]) if compare else None
        if j:
            jy, js, jx = j.get("yours_net_ns") or j.get("yours_ns"), j.get("sglang_ns"), j.get("speedup")
            dy = 100 * ((s.get("ours_net_ns") or 0) / jy - 1) if jy else float("nan")
            ds = 100 * (s["baseline_ns"] / js - 1) if (js and sgl and s.get("baseline_mode") == "paired") else float("nan")
            line += f" | {js / 1e3:>9.2f} {jy / 1e3:>9.2f} {jx:>7.3f}x {dy:>+7.1f} {ds:>+7.1f}"
        log(line)


def compare_summary(shapes, compare) -> dict:
    if not compare:
        return {}
    dy, ds, xs = [], [], []
    for s in shapes:
        j = compare["shapes"].get(s["label"])
        jy = (j or {}).get("yours_net_ns") or (j or {}).get("yours_ns")
        if not jy or not s.get("ours_net_ns"):
            continue
        dy.append(s["ours_net_ns"] / jy - 1)
        if s.get("baseline_mode") == "paired" and j.get("sglang_ns"):
            ds.append(s["baseline_ns"] / j["sglang_ns"] - 1)
        if s.get("speedup") and j.get("speedup"):
            xs.append(s["speedup"] / j["speedup"] - 1)
    f = lambda v: round(100 * statistics.median(v), 2) if v else None  # noqa: E731
    g = lambda v: round(100 * statistics.fmean([abs(x) for x in v]), 2) if v else None  # noqa: E731
    return {"profile": compare["path"], "judge_speedup": compare.get("summary", {}).get("speedup"),
            "matched_shapes": len(dy), "ours_time_median_dpct": f(dy), "ours_time_mean_abs_dpct": g(dy),
            "sglang_time_median_dpct": f(ds), "sglang_time_mean_abs_dpct": g(ds),
            "shape_speedup_median_dpct": f(xs)}


# ------------------------------------------------------------------------------------------------ main
class Interrupted(BaseException):
    """SIGTERM (run_all timeout / STOP_NOW / deadline). BaseException: shape-level `except Exception` must not eat it."""


_TERM = {"flag": False}


def _on_sigterm(signum, frame):
    _TERM["flag"] = True
    raise Interrupted()


def detail_rows(shapes):
    return [{k: v for k, v in s.items() if not k.startswith("_") and k != "pairs"} for s in shapes]


def per_shape(shapes):
    return {s["label"]: {"ours_us": round(s["ours_net_ns"] / 1e3, 3) if s.get("ours_net_ns") else None,
                         "sglang_us": round(s["baseline_ns"] / 1e3, 3) if s.get("baseline_ns") else None,
                         "speedup": s.get("speedup"), "status": s.get("status")} for s in shapes}


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    cand_path = Path(args.candidate).resolve()
    if not cand_path.exists():
        log(f"no such file {cand_path}")
        return 2
    problem_arg = args.problem
    if problem_arg is None:
        first = cand_path.read_text().splitlines()[0]
        m = re.match(r"#\s*okc:\s*problem=(\S+)", first)
        problem_arg = m.group(1) if m else "bf16"
    out_dir = Path(args.out).resolve() if args.out else None
    sandbox = rc.sandbox_dir("okc_replica_")
    if args.cold_cache:
        os.environ["TRITON_CACHE_DIR"] = str(sandbox / "triton_cache")
        os.environ["TORCH_EXTENSIONS_DIR"] = str(sandbox / "torch_ext")
        # some files build into tempfile.gettempdir()/<name> (load_inline build_directory): cold means a fresh tmp too
        (sandbox / "tmp").mkdir(exist_ok=True)
        os.environ["TMPDIR"] = str(sandbox / "tmp")
        tempfile.tempdir = str(sandbox / "tmp")
    import torch

    summary = {"candidate": str(cand_path), "label": args.label or cand_path.stem, "status": "error",
               "candidate_sha256": rc.file_sha256(cand_path), "argv": sys.argv[1:] if argv is None else list(argv),
               "timer": timer_settings(args), "check_policy": args.check,
               "fields": "fast (first input)" if args.fast_fields else ("per input, cached" if not args.no_fields_cache
                                                                        else "per input")}
    jpath = Path(args.json).resolve() if args.json else (out_dir / "replica.json" if out_dir else None)
    st = {"shapes": [], "tests": [], "n_cases": 0}

    def write_json():
        if jpath:
            jpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = jpath.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(summary, indent=1, default=str))
            tmp.replace(jpath)

    def checkpoint():
        """replica.json with everything measured so far (status 'partial' until finish())."""
        summary.update(status="partial", shapes_detail=detail_rows(st["shapes"]), per_shape=per_shape(st["shapes"]),
                       n_shapes=len(st["shapes"]), n_cases=st["n_cases"], total_s=round(time.time() - t_start, 1))
        with contextlib.suppress(Exception):
            write_json()

    def finish(code: int, extra=None):
        summary.update(extra or {})
        summary["total_s"] = round(time.time() - t_start, 1)
        payload = {k: v for k, v in summary.items() if k not in ("shapes_detail", "tests_detail", "per_shape", "env",
                                                                 "argv", "lint")}
        if jpath:
            write_json()
            payload["json"] = str(jpath)
        log("REPLICA_SUMMARY " + json.dumps(payload, default=str))
        return code

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return _main_body(args, torch, cand_path, problem_arg, sandbox, summary, st, checkpoint, finish)
    except Interrupted:
        log("[replica] SIGTERM: writing what was measured so far")
        done = st["shapes"]
        return finish(5, {"status": "interrupted", "shapes_detail": detail_rows(done), "per_shape": per_shape(done),
                          "n_shapes": len(done), "n_cases": st["n_cases"],
                          "failed_shapes": [s["label"] for s in done if s.get("status") != "pass"]})


def _main_body(args, torch, cand_path, problem_arg, sandbox, summary, st, checkpoint, finish) -> int:
    try:
        env = rc.gpu_env()
    except Exception as e:  # noqa: BLE001
        log(f"no usable GPU: {rc.fmt_exc(e)}")
        return finish(2, {"error": "no gpu"})
    small = args.small_weights == "yes" or (args.small_weights == "auto" and env["mem_gb"] < 40)
    prob = rc.Problem(problem_arg, small_weights=small, router_seed=args.router_seed)
    prob.use_fields_cache = not args.no_fields_cache
    summary.update(problem=prob.name, track=prob.track, env=env, small_weights=small)
    lint = rc.lint_candidate(cand_path)
    if lint:
        log("lint: " + "; ".join(lint))
    summary["lint"] = lint
    log(f"[replica] {prob.name}  candidate={cand_path}  gpu={env['gpu']} ({env['sms']} SMs, {env.get('l2_mb')} MB L2)"
        f"  torch={env['torch']} triton={env.get('triton')}")
    if not env["is_h200"]:
        log("[replica] NOTE: not an H200 SXM -- timings are NOT judge-comparable (correctness/tooling check only)")

    cases = select_cases(prob, args)
    st["n_cases"] = len(cases)
    subset = bool(args.shapes or args.shapes_re or args.nearby_only or args.shape)
    compare = None
    prof_path = rc.find_profile(args.compare, cand_path, prob.pdir) if args.compare else None
    if args.compare and prof_path is None:
        log(f"[replica] --compare {args.compare}: no profile found")
    if prof_path:
        compare = rc.load_okc_profile(prof_path)
        log(f"[replica] comparing with okc profile {prof_path} (judge speedup "
            f"{compare.get('summary', {}).get('speedup')})")
        summary["compare_profile"] = str(prof_path)

    # weights
    t0 = time.time()
    weights = prob.make_weights(prob.scored()) if prob.has_weights else None
    torch.cuda.synchronize()
    summary["weights_s"] = round(time.time() - t0, 1)
    summary["router"] = prob.router_key
    clone = args.clone_weights == "yes" or (args.clone_weights == "auto" and env["mem_gb"] >= 40)

    # candidate: import + prepare (judge limit: prepare <= 300 s, whole run <= 10 min)
    try:
        cand = rc.Side("candidate", cand_path, "submission", prob, weights,
                       None if args.no_sandbox else sandbox / "cand", clone_weights=clone)
    except Exception as e:  # noqa: BLE001
        log(f"[replica] candidate import/prepare failed: {rc.fmt_exc(e, 2000)}")
        return finish(2, {"error": "candidate import/prepare: " + rc.fmt_exc(e)})
    log(f"[replica] candidate import {cand.import_s:.1f}s prepare {cand.prepare_s:.1f}s"
        + ("  [prepare > 300 s: the judge would fail this]" if cand.prepare_s > 300 else ""))
    summary.update(import_s=round(cand.import_s, 1), prepare_s=round(cand.prepare_s, 1))

    # tests
    tests = []
    if not args.no_tests:
        log(f"[replica] tests ({len(prob.tests())})")
        tests = run_tests(torch, prob, cand, weights, args)
        st["tests"] = tests
        n_ok = sum(t["ok"] for t in tests)
        summary.update(tests=len(prob.tests()), tests_passed=n_ok, tests_detail=tests)
        log(f"[replica] tests {n_ok}/{len(prob.tests())} passed")
        checkpoint()
        if n_ok != len(prob.tests()) and not args.keep_going:
            return finish(1, {"status": "tests_failed"})
    if args.tests_only:
        return finish(0 if all(t["ok"] for t in tests) else 1, {"status": "tests_only"})

    # reference side: SGLang baseline (default), an incumbent (--vs), or cached / stand-in numbers
    ref_side = None
    baseline_file = Path(args.baseline).resolve() if args.baseline else prob.pdir / "baseline.py"
    cpath = cache_path(args, prob, baseline_file, env["gpu"])
    cached_all = {}
    if args.vs:
        try:
            ref_side = rc.Side("incumbent", Path(args.vs).resolve(), "incumbent", prob, weights,
                               None if args.no_sandbox else sandbox / "inc", clone_weights=clone)
            summary["vs"] = str(Path(args.vs).resolve())
            summary["vs_sha256"] = rc.file_sha256(Path(args.vs).resolve())
            log(f"[replica] reference side = incumbent {args.vs} (speedups are incumbent / candidate)")
        except Exception as e:  # noqa: BLE001
            log(f"[replica] incumbent import/prepare failed: {rc.fmt_exc(e, 1500)}")
            return finish(2, {"error": "incumbent: " + rc.fmt_exc(e)})
    elif not args.no_baseline:
        try:
            ref_side = rc.Side("baseline", baseline_file, "baseline", prob, weights,
                               None if args.no_sandbox else sandbox / "base", clone_weights=clone)
            log(f"[replica] SGLang baseline import {ref_side.import_s:.1f}s prepare {ref_side.prepare_s:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"[replica] SGLang baseline unavailable ({rc.fmt_exc(e, 200)}); "
                + ("using cached / stand-in SGLang times" if (compare or cpath.exists()) else "absolute times only"))
    if ref_side is None and not args.vs:
        cached_all = read_cache(cpath)
        if cached_all:
            log(f"[replica] cached SGLang timings: {cpath} ({len(cached_all)} shapes)")
    summary["baseline_cache"] = str(cpath)

    timer = rc.Timer(flush_mb=args.flush_mb, gate_us=args.gate_us, order=args.order, kind=args.flush_kind)
    log(f"[replica] timer: {args.flush_kind} flush {args.flush_mb} MB, gate {args.gate_us:.0f} us "
        f"({timer.cycles_per_us:.0f} cycles/us), order {args.order}")

    shapes = st["shapes"]
    crashed = False
    for i, case in enumerate(cases):
        if _TERM["flag"]:  # SIGTERM arrived while a CUDA call was unwinding (exception replaced): stop anyway
            raise Interrupted()
        lab = rc.case_label(case)
        cached = cached_all.get(lab) if ref_side is None else None
        standin = (compare or {}).get("shapes", {}).get(lab) if (ref_side is None and cached is None) else None
        try:
            res = time_shape(torch, i, case, prob, cand, ref_side, timer, weights, args, cached, standin)
        except Exception as e:  # noqa: BLE001
            msg = rc.fmt_exc(e, 1500)
            log(f"  shape {i} {lab}: ERROR {msg}")
            shapes.append({"index": i, "case": {k: v for k, v in case.items() if not k.startswith("_")},
                           "label": lab, "status": "error", "error": msg})
            crashed = True
            checkpoint()
            if "illegal" in msg or "CUDA error" in msg or "device-side assert" in msg:
                log("  sticky CUDA error: stopping")
                break
            continue
        shapes.append(res)
        checkpoint()
        sp = res.get("speedup")
        bad = "" if res["status"] == "pass" else "  CHECK FAILED: " + "; ".join(c["msg"] for c in res["checks"] if not c["ok"])[:300]
        if not args.quiet:
            log(f"  [{i + 1}/{len(cases)}] {lab}: ours {res['ours_net_ns'] / 1e3:.2f} us"
                + (f"  sglang {res['baseline_ns'] / 1e3:.2f} us  x{sp:.3f} ({res['baseline_mode']})" if sp else "")
                + f"  ov {res['replay_overhead']['overhead_ns'] / 1e3:.2f}  [{res['wall_s']:.1f}s]{bad}")
            if args.kernels and res.get("kernels"):
                log(fmt_kernel_table(res["kernels"]))
                if res.get("baseline_kernels"):
                    log("  SGLang:\n" + fmt_kernel_table(res["baseline_kernels"]))
        # cache SGLang timings for later --no-baseline runs (true baseline, paired runs) as soon as they exist
        if ref_side is not None and not args.vs and res.get("baseline_runs_ns"):
            with contextlib.suppress(Exception):
                write_cache(cpath, {lab: {"runs_ns": res["baseline_runs_ns"],
                                          "overhead_ns": res["replay_overhead"]["overhead_ns"],
                                          "one_ns": res["replay_overhead"]["one_ns"],
                                          "two_ns": res["replay_overhead"]["two_ns"],
                                          "when": time.strftime("%Y-%m-%d %H:%M:%S"), "reps": res["reps"],
                                          "timer": timer_settings(args)}})
    if ref_side is not None and not args.vs:
        n_c = sum(1 for s in shapes if s.get("baseline_runs_ns"))
        if n_c:
            log(f"[replica] cached SGLang timings for {n_c} shapes -> {cpath}")
    if prob.fields_cache is not None:
        summary["fields_cache"] = {"path": str(prob.fields_cache.path), "hits": prob.fields_cache.hits,
                                   "misses": prob.fields_cache.misses}

    scored = [s for s in shapes if not str(s["case"].get("load", "")).startswith("nearby")]
    nearby = [s for s in shapes if str(s["case"].get("load", "")).startswith("nearby")]
    agg = rc.aggregate(scored) if scored else {"speedup": None}
    if scored:
        print_table([s for s in scored if s.get("status") != "error"], compare, "scored shapes")
    nb = {}
    if nearby:
        print_table([s for s in nearby if s.get("status") != "error"], None, "nearby shapes (weight 1 each)")
        sps = [s["speedup"] for s in nearby if s.get("speedup")]
        if sps:
            nb = {"geomean_speedup": math.exp(sum(math.log(x) for x in sps) / len(sps)), "min_speedup": min(sps),
                  "n": len(sps)}
            log(f"nearby: geomean x{nb['geomean_speedup']:.3f}  min x{nb['min_speedup']:.3f}  ({len(sps)} shapes)")
    cmp = compare_summary(scored, compare)
    sp = agg.get("speedup")
    modes = sorted({s.get("baseline_mode", "?") for s in shapes if s.get("status") != "error"})
    if sp:
        ci = agg["speedup_ci"]
        raw = agg.get("speedup_ci_raw")
        log(f"\nspeedup {sp:.4f}  ci [{ci[0]:.4f} {ci[1]:.4f}]"
            + (f"  ci_raw [{raw[0]:.4f} {raw[1]:.4f}]" if raw else "") + f"  score_us~{agg['score_us_approx']:.1f}"
            f"  baseline={'/'.join(modes)}" + ("  vs=" + args.vs if args.vs else ""))
        for name, ld in agg["loads"].items():
            log(f"  load {name:<12} sglang {ld['sglang_us']:9.1f} us  ours {ld['ours_us']:9.1f} us  x{ld['speedup']:.3f}")
    if cmp:
        log(f"vs judge: judge speedup {cmp['judge_speedup']}, replica {sp}; our times median {cmp['ours_time_median_dpct']}% "
            f"(mean |d| {cmp['ours_time_mean_abs_dpct']}%), SGLang times median {cmp['sglang_time_median_dpct']}% "
            f"over {cmp['matched_shapes']} shapes")
    failed = [s["label"] for s in shapes if s.get("status") != "pass"]
    status = "ok" if not failed and not crashed else ("crash" if crashed else "check_failed")
    complete = (status == "ok" and not subset and not args.nearby and len(shapes) == len(cases)
                and len(scored) == len(prob.scored()))
    code = 0 if status == "ok" else (4 if crashed else 1)
    return finish(code, {"status": status, "speedup": sp, "speedup_ci": agg.get("speedup_ci"),
                         "speedup_ci_raw": agg.get("speedup_ci_raw"),
                         "score_us_approx": agg.get("score_us_approx"), "loads": agg.get("loads"),
                         "baseline_mode": "/".join(modes), "nearby": nb, "compare": cmp, "failed_shapes": failed,
                         "n_shapes": len(shapes), "scored_complete": complete, "shapes_detail": detail_rows(shapes),
                         "per_shape": per_shape(shapes)})


if __name__ == "__main__":
    sys.exit(main())
