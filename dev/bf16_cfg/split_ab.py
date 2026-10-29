#!/usr/bin/env python3
"""Time two muse_bf16_proj arms in separate processes.

judge_replica --vs loads both arms in one process. v18's rr_small_t keeps a
function-local `static bool configured` and calls
cudaFuncSetAttribute(..., NonPortableClusterSizeAllowed, 1) once, without
checking the return. A second copy of that kernel name in the same process
then launches with CUDA_ERROR_INVALID_CLUSTER_SIZE (912). Job 0592 did that:
the A/A copy adopted 27/30 and the frozen arm in the same process adopted 0.
The frozen file is fine on the judge, which loads one module per process.

This harness never loads both arms together. It prepares each arm alone and
aborts before any timing process starts unless both adopt sets equal the
frozen HYBRID_ADOPT list. Timing is one fresh process per arm. --order swaps
which process launches first across repeats.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "dev/r13_hybrid/cand_r13_hybrid_frozen.py"
_SUM = re.compile(r"\[hyb-sum\] adopt=(\S+) n=(\d+)/30\b")
_KEYS = re.compile(r"\[split-ab\] adopt-keys (\S*)")


def expected_adopt(text: str | None = None) -> list[str]:
    body = text if text is not None else FROZEN.read_text()
    m = re.search(r"HYBRID_ADOPT = \((.*?)\)\n", body, re.S)
    if not m:
        raise SystemExit("HYBRID_ADOPT missing from the frozen file")
    pairs = re.findall(r"\('([A-Za-z0-9_]+)', (\d+)\)", m.group(1))
    if len(pairs) != 27:
        raise SystemExit(f"HYBRID_ADOPT has {len(pairs)} pairs, expected 27")
    return [f"{layer}:{m}" for layer, m in pairs]


def parse_hyb_sum(text: str) -> list[str]:
    found = _SUM.findall(text)
    if not found:
        raise ValueError("no [hyb-sum]")
    raw, n_s = found[-1]
    n = int(n_s)
    keys = [] if raw == "-" else raw.split(",")
    if len(keys) != n:
        raise ValueError(f"adopt list {len(keys)} != n={n}")
    if "v18 arm failed" in text or "router small launch failed" in text:
        raise ValueError("v18 arm failed")
    return keys


def parse_state_keys(text: str) -> list[str]:
    found = _KEYS.findall(text)
    if not found:
        raise ValueError("no adopt-keys")
    raw = found[-1]
    return [] if raw == "-" else raw.split(",")


def adopt_error(cand: list[str], base: list[str], expected: list[str]) -> str | None:
    cs, bs, es = set(cand), set(base), set(expected)
    if cs == es and bs == es and len(cand) == len(es) and len(base) == len(es):
        return None
    return (
        f"cand n={len(cs)} base n={len(bs)} expected n={len(es)} "
        f"cand_only={sorted(cs - es)[:6]} cand_missing={sorted(es - cs)[:6]} "
        f"base_missing={sorted(es - bs)[:6]}"
    )


def _stream(cmd: list[str], log_path: Path, timeout: int) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as fh:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    text = log_path.read_text(errors="replace")
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    return proc.returncode, text


def prepare_only(path: Path) -> int:
    sys.path.insert(0, str(ROOT / "h200"))
    import replica_core as rc
    import torch

    env = rc.gpu_env()
    small = env["mem_gb"] < 40
    prob = rc.Problem("muse_bf16_proj", small_weights=small)
    weights = prob.make_weights(prob.scored())
    torch.cuda.synchronize()
    sandbox = rc.sandbox_dir("okc_bf16_prep_")
    side = rc.Side("candidate", path.resolve(), "submission", prob, weights,
                   sandbox / "cand", clone_weights=env["mem_gb"] >= 40)
    hyb = (side.state or {}).get("hyb_m") or {}
    keys = [f"{layer}:{m}" for layer, m in hyb]
    shown = ",".join(keys) if keys else "-"
    print(f"[split-ab] prepare-only {path} prepare_s={side.prepare_s:.1f}", flush=True)
    print(f"[split-ab] adopt-keys {shown}", flush=True)
    return 0


def _check_log(text: str, expected: list[str], who: str, phase: str) -> list[str]:
    try:
        printed = parse_hyb_sum(text)
    except ValueError as exc:
        raise SystemExit(f"[split-ab] {who} adopt unreadable ({exc}); {phase}")
    if "[split-ab] adopt-keys " in text:
        try:
            state = parse_state_keys(text)
        except ValueError as exc:
            raise SystemExit(f"[split-ab] {who} state keys unreadable ({exc}); {phase}")
        if set(state) != set(printed) or len(state) != len(printed):
            raise SystemExit(
                f"[split-ab] {who} [hyb-sum] n={len(printed)} != state n={len(state)}; {phase}")
    err = adopt_error(printed, printed, expected)
    if err:
        raise SystemExit(f"[split-ab] {who} {err}; {phase}")
    return printed


def _time_one(path: Path, solo: Path, reps: int, expected: list[str]) -> tuple[int, dict]:
    cmd = [
        sys.executable, str(ROOT / "h200/judge_replica.py"), str(path),
        "--no-tests", "--no-baseline", "--check", "ends",
        "--reps", str(reps), "--kernels", "--json", str(solo),
    ]
    rc, text = _stream(cmd, solo.with_suffix(".log"), 700)
    if not solo.exists():
        raise SystemExit(f"[split-ab] no timing json for {path.name} rc={rc}; not reporting")
    _check_log(text, expected, f"timing {path.name}", "not reporting")
    return rc, json.loads(solo.read_text())


def _merge(cand: dict, base: dict) -> list[dict]:
    by_base = {row.get("label"): row for row in base.get("shapes_detail") or []}
    merged = []
    for row in cand.get("shapes_detail") or []:
        lab = row.get("label")
        other = by_base.get(lab)
        if other is None:
            raise SystemExit(f"[split-ab] baseline missing shape {lab}; not reporting")
        ours = row.get("ours_net_ns")
        inc = other.get("ours_net_ns")
        if not ours or not inc:
            raise SystemExit(f"[split-ab] missing net time for {lab}; not reporting")
        status = "pass" if row.get("status") == "pass" and other.get("status") == "pass" else "fail"
        speedup = inc / ours
        merged.append({
            "index": row.get("index"),
            "case": row.get("case"),
            "label": lab,
            "status": status,
            "reps": row.get("reps"),
            "sol_ns": row.get("sol_ns"),
            "ours_net_ns": ours,
            "baseline_ns": inc,
            "baseline_mode": "split_process",
            "speedup": speedup,
            "speedup_of_medians": speedup,
            "kernels": row.get("kernels"),
            "baseline_kernels": other.get("kernels"),
            "checks": row.get("checks"),
            "baseline_checks": other.get("checks"),
            "runs_ns": row.get("runs_ns"),
            "baseline_runs_ns": other.get("runs_ns"),
            "replay_overhead": row.get("replay_overhead"),
            "baseline_replay_overhead": other.get("replay_overhead"),
        })
    if len(merged) != 30 or len(by_base) != 30:
        raise SystemExit(f"[split-ab] shape count cand={len(merged)} base={len(by_base)}; not reporting")
    return merged


def run_pair(cand: Path, base: Path, order: str, reps: int, out: Path) -> int:
    if out.exists():
        out.unlink()
    expected = expected_adopt()
    print(f"[split-ab] expect n={len(expected)} order={order} reps={reps}", flush=True)
    arms = {"cand": cand.resolve(), "base": base.resolve()}
    for name in ("cand", "base"):
        log = out.with_name(out.stem + f".{name}.prep.log")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--prepare-only", str(arms[name])]
        rc, text = _stream(cmd, log, 420)
        if rc != 0:
            raise SystemExit(f"[split-ab] prepare-only {name} rc={rc}; abort before timing")
        keys = _check_log(text, expected, f"prepare {name}", "abort before timing")
        print(f"[split-ab] prepare {name} n={len(keys)} ok", flush=True)
    print("[split-ab] adopt counts equal; starting timing", flush=True)
    first, second = ("cand", "base") if order == "cand-first" else ("base", "cand")
    print(f"[split-ab] timing order {first} then {second}", flush=True)
    rcs = {}
    data = {}
    for name in (first, second):
        solo = out.with_name(out.stem + f".{name}.json")
        rcs[name], data[name] = _time_one(arms[name], solo, reps, expected)
    shapes = _merge(data["cand"], data["base"])
    failed = [row["label"] for row in shapes if row["status"] != "pass"]
    payload = {
        "candidate": str(arms["cand"]),
        "vs": str(arms["base"]),
        "label": cand.stem,
        "status": "ok" if not failed else "checks_failed",
        "harness": "split_process",
        "timing_order": order,
        "adopt_n": len(expected),
        "problem": "muse_bf16_proj",
        "check_policy": "ends",
        "prepare_s": data["cand"].get("prepare_s"),
        "vs_prepare_s": data["base"].get("prepare_s"),
        "n_shapes": len(shapes),
        "failed_shapes": failed,
        "scored_complete": len(shapes) == 30 and not failed,
        "shapes_detail": shapes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(out)
    print(f"[split-ab] wrote {out} status={payload['status']} failed={len(failed)}", flush=True)
    return 0 if rcs["cand"] == 0 and rcs["base"] == 0 and not failed else 1


def selftest() -> int:
    expected = expected_adopt()
    if len(expected) != 27 or len(set(expected)) != 27:
        raise SystemExit("expected adopt set is not 27 unique shapes")
    good = (
        "[hyb-sum] adopt=" + ",".join(expected) + " n=27/30 ours_s=1 v18_s=1 prep=2 lab=0\n"
        "[split-ab] adopt-keys " + ",".join(expected) + "\n"
    )
    if parse_hyb_sum(good) != expected:
        raise SystemExit("parse_hyb_sum dropped a shape")
    if set(parse_state_keys(good)) != set(expected):
        raise SystemExit("parse_state_keys dropped a shape")
    if adopt_error(expected, list(reversed(expected)), expected) is not None:
        raise SystemExit("equal sets were rejected")
    empty = "[hyb-sum] adopt=- n=0/30 ours_s=3 v18_s=0 prep=8 lab=0\n"
    try:
        parse_hyb_sum(empty + "v18 arm failed (UnboundLocalError)\n")
    except ValueError:
        pass
    else:
        raise SystemExit("v18 arm failed was accepted")
    if adopt_error([], expected, expected) is None:
        raise SystemExit("empty vs 27 was accepted")
    dropped = expected[:-1]
    if adopt_error(dropped, dropped, expected) is None:
        raise SystemExit("a shared shorter set was accepted")
    # 0592 pattern: candidate 27, baseline 0 after rc 912.
    if adopt_error(expected, [], expected) is None:
        raise SystemExit("27 vs 0 was accepted")
    print(f"split_ab selftest ok expected={len(expected)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prepare-only", type=Path)
    ap.add_argument("--cand", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--order", choices=["cand-first", "base-first"])
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.prepare_only:
        return prepare_only(args.prepare_only)
    if not (args.cand and args.base and args.order and args.json):
        ap.error("need --cand --base --order and --json")
    if args.reps < 2:
        ap.error("--reps must be >= 2")
    return run_pair(args.cand, args.base, args.order, args.reps, args.json)


if __name__ == "__main__":
    raise SystemExit(main())
