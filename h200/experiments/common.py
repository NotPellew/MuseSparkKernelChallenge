"""Helpers for experiment manifests (experiments/<track>.py). Each helper returns one experiment dict.

Placeholders inside cmd strings/lists, filled by run_all.py: {py} python, {repo} repo root, {h200} this toolkit,
{out} the experiment's own output dir, {stamp} run id, {results} results/<stamp>.
Paths given to helpers are repo-relative.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBLEM_DIR = {"bf16": "", "attention": "problems/attention_decode", "moe": "problems/moe_w4a16",
               "decode": "problems/decode_layer", "prefill": "problems/prefill_layer"}
# Rough H200 wall time of one full replica run (tests + all scored shapes, judge repetition counts, paired with
# SGLang) incl. imports / compile / prepare. Refine after the first rental (analyze.py prints actual vs estimate).
EST_FULL = {"bf16": 150, "attention": 240, "moe": 300, "decode": 420, "prefill": 480}
EST_NOTESTS_CACHED = {"bf16": 70, "attention": 120, "moe": 150, "decode": 240, "prefill": 300}
EST_TESTS = {"bf16": 20, "attention": 40, "moe": 30, "decode": 90, "prefill": 120}  # the problem's pre-timing tests


def frozen_copy(compare: str) -> str | None:
    """The frozen copy (h200/calib/, see freeze_calib.py) of the file the judge timed for this okc profile."""
    try:
        man = json.loads((REPO / "h200" / "calib" / "MANIFEST.json").read_text())
    except Exception:  # noqa: BLE001
        return None
    profs = []
    for pat in compare.split(";"):
        hits = sorted(glob.glob(str(REPO / pat.strip())))
        profs += [str(Path(h).relative_to(REPO)) for h in hits]
    for key, m in man.items():
        if m.get("profile") in profs and (REPO / "h200" / key).exists():
            return f"h200/{key}"
    return None


def has_candidates(track: str) -> bool:
    return bool([f for f in glob.glob(str(REPO / "h200" / "candidates" / track / "*.py"))
                 if not Path(f).name.startswith("_")])


def pdir(track: str) -> str:
    return PROBLEM_DIR[track]


def rel(track: str, f: str) -> str:
    """'submission.py' -> problems/<track>/submission.py ; already-qualified paths pass through."""
    if "/" in f:
        return f
    d = PROBLEM_DIR[track]
    return f"{d}/{f}" if d else f


def replica(track: str, name: str, cand: str, args: str = "", phase: str = "P2", priority: int = 50,
            est_s: float | None = None, needs=("gpu",), decides: str = "", **kw) -> dict:
    """One judge_replica run of one file."""
    cmd = ["{py}", "{h200}/judge_replica.py", rel(track, cand), "--problem", track, "--out", "{out}"] + args.split()
    return dict(name=f"{track}.{name}", track=track, phase=phase, priority=priority,
                est_s=est_s or EST_FULL[track], cmd=cmd, needs=tuple(needs), decides=decides, **kw)


def calib(track: str, cand: str, compare: str, name: str | None = None, priority: int = 10, args: str = "--no-tests",
          est_s: float | None = None, decides: str = "", needs=("gpu",), **kw) -> dict:
    """P1: replica on a file the judge already timed, paired with SGLang, compared shape by shape with the judge's
    okc profile (`compare`: one profile path). Runs the FROZEN copy of the profiled file when freeze_calib.py made
    one (h200/calib/), else the live `cand` (flagged). Fills the SGLang timing cache that later --no-baseline runs
    reuse; a full-shape calibration of the incumbent also stands in for the tournament's incumbent run."""
    stem = Path(cand).stem
    fz = frozen_copy(compare)
    path = fz or cand
    note = "" if fz else " [LIVE file, not frozen: run h200/freeze_calib.py]"
    return replica(track, f"calib.{name or stem}", path, f"{args} --compare {compare} --label {stem}", phase="P1",
                   priority=priority, est_s=est_s or EST_NOTESTS_CACHED[track] + 60, needs=needs,
                   decides=(decides or f"how far rental timings sit from the judge for {track} ({stem}); "
                                       f"per-shape bias to apply to every later {track} number") + note, **kw)


def tournament(track: str, name: str = "tournament", candidates=None, incumbent: str | None = None,
               args: str = "--no-baseline --check ends", compare: str | None = None,
               est_s_each: float | None = None, phase: str = "P2",
               priority: int = 50, duel: bool = True, duel_threshold: float = 0.01, duel_args: str = "",
               decides: str = "", needs=("gpu",), duel_est_s: float | None = None, **kw) -> dict:
    """Evaluate N candidate files with judge_replica (each in its own subprocess) and rank them: by speedup vs
    SGLang (cached / paired) and by load-weighted time vs the incumbent run in the same session. The incumbent run is
    skipped when a P1 calibration of the same file (same sha256, all shapes) finished ok; otherwise it runs with
    --no-tests. If the winner beats the incumbent by more than duel_threshold, a paired --vs duel (winner vs
    incumbent, same process, swapped order, every repetition checked) confirms it."""
    candidates = list(candidates or [f"h200/candidates/{track}/*.py"])
    if compare:  # stand-in SGLang times (the incumbent's okc profile) for shapes missing from the SGLang cache
        args = f"{args} --compare {compare}"
    base = est_s_each or EST_NOTESTS_CACHED[track]
    return dict(name=f"{track}.{name}", track=track, kind="tournament", problem=track, phase=phase,
                priority=priority, candidates=candidates, incumbent=rel(track, incumbent) if incumbent else None,
                args=args, est_s_each=base + (0 if "--no-tests" in args else EST_TESTS[track]), est_s_inc=base,
                duel=duel, duel_threshold=duel_threshold, duel_args=duel_args or "--check all",
                duel_est_s=duel_est_s or base + 60, needs=tuple(needs),
                decides=decides or f"which {track} candidate (if any) beats the incumbent on the H200", **kw)


def ncu(track: str, name: str, cand: str, index: int | None = None, shape: str | None = None, kernel: str = ".*",
        count: int = 1, full_count: int = 2, set_: str = "both", mode: str = "graph", graph_profiling: str = "node",
        priority: int = 50, est_s: float = 240, decides: str = "", needs=("gpu", "ncu"), graph_totals: bool = True,
        fast_kernel: str | None = None, **kw) -> dict:
    """P3: Nsight Compute fast metrics on `count` graph replays + --set full on the first `full_count` kernels
    matching `kernel` (regex on demangled names). fast_kernel: a different regex for the fast set only (e.g. ".*" =
    every kernel of the replay, while --set full stays on `kernel`). graph_totals=False skips ncu.sh's extra
    whole-graph pass (one more process with import + prepare)."""
    cmd = ["bash", "{h200}/ncu.sh", "--cand", rel(track, cand), "--problem", track, "--kernel", kernel,
           "--count", str(count), "--full-count", str(full_count), "--set", set_, "--mode", mode,
           "--graph-profiling", graph_profiling, "--out", "{out}", "--name", name]
    if index is not None:
        cmd += ["--index", str(index)]
    if shape:
        cmd += ["--shape", shape]
    if not graph_totals:
        cmd += ["--no-graph-totals"]
    if fast_kernel is not None:
        cmd += ["--fast-kernel", fast_kernel]
    return dict(name=f"{track}.ncu.{name}", track=track, phase="P3", priority=priority, est_s=est_s, cmd=cmd,
                needs=tuple(needs), decides=decides, **kw)


def nsys(track: str, name: str, cand: str, index: int | None = None, shape: str | None = None, iters: int = 3,
         priority: int = 60, est_s: float = 120, decides: str = "", needs=("gpu", "nsys"), **kw) -> dict:
    cmd = ["bash", "{h200}/nsys.sh", "--cand", rel(track, cand), "--problem", track, "--iters", str(iters),
           "--out", "{out}", "--name", name]
    if index is not None:
        cmd += ["--index", str(index)]
    if shape:
        cmd += ["--shape", shape]
    return dict(name=f"{track}.nsys.{name}", track=track, phase="P3", priority=priority, est_s=est_s, cmd=cmd,
                needs=tuple(needs), decides=decides, **kw)


def shell(track: str, name: str, cmd, phase: str = "P4", priority: int = 50, est_s: float = 120, needs=("gpu",),
          decides: str = "", **kw) -> dict:
    """Anything else: a command string (run with bash -c) or argv list."""
    return dict(name=f"{track}.{name}", track=track, phase=phase, priority=priority, est_s=est_s, cmd=cmd,
                needs=tuple(needs), decides=decides, **kw)
