#!/usr/bin/env python3
"""XP1 v3 timing attempt launcher (= v2 launcher; run/logged modules stay the pinned v2 files, trace report + analyzer are the v3 repairs). Reuses the REVIEWED warm-v2 containment (xp1_warm_launcher.Attempt / contain / subreaper) with ONE
shared whole-attempt deadline; steps: closure -> receipts + clock precondition -> build (unchanged v1) -> warm (v2 gates + timer proof) -> B1 -> B2
(each under a 100 ms nvidia-smi log) -> nsys profile of the fixed 16-cell H1 schedule (own smi log) -> stats export -> strict trace report ->
post closure -> strict analysis. A failed/missing profile, clock, closure or receipt is INVALID, never a verdict.

  python3 xp1v3_launcher.py --seal <md5 of xp1_v3/MD5SUMS> [--out DIR] [--deadline 1800] (repo root, okc_dev, exclusive queue, root-locked 1830/3201)
Exit 0 only for a verdict (`XP1V3 VERDICT ALU9_*`); 3 for INVALID."""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xp1_warm_v2"))
import xp1_warm_launcher as wl  # noqa: E402  (pinned; its sha is in MD5SUMS)

REPO, X1 = wl.REPO, wl.X1
V2 = HERE.parent / "xp1_v2"


def closure(seal: str | None) -> dict:
    mf = HERE / "MD5SUMS"
    rec = {"manifest_md5": wl.md5(mf), "time": time.strftime("%FT%TZ", time.gmtime()), "ok": True, "why": None, "entries": 0}
    if seal is not None and rec["manifest_md5"] != seal:
        rec.update(ok=False, why=f"MD5SUMS md5 {rec['manifest_md5']} != root-supplied seal {seal}")
        return rec
    for line in mf.read_text().splitlines():
        if line.strip():
            want, rel = line.split(None, 1)
            rec["entries"] += 1
            if wl.md5(HERE / rel.strip()) != want:
                rec.update(ok=False, why=f"{rel.strip()} differs from the pinned {want}")
                return rec
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--deadline", type=float, default=1800.0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--nvidia-smi", default="nvidia-smi")
    ap.add_argument("--nsys", default="nsys")
    ap.add_argument("--sm", type=int, default=1830)
    ap.add_argument("--mem", type=int, default=3201)
    a = ap.parse_args()
    out = Path(a.out) if a.out else REPO / "h200" / "results" / ("xp1v3_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        print(f"XP1V3 INVALID results dir {out} is not empty")
        sys.exit(3)
    att = wl.Attempt(out, a.deadline)
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, att.on_signal)
    py, smi = a.python, a.nvidia_smi

    def run(name, cmd, cap, tolerate_leftover=False):
        """att.step; for the nsys steps a killed leftover profiler daemon is recorded but not fatal (the warm rule 'leftover = failure' stays for everything else)."""
        rc = att.step(name, cmd, cap)
        if att.fail and tolerate_leftover and att.fail.startswith(f"{name}: left descendant") and ";" not in att.fail:
            att.events.append({"why": f"{name}: tolerated killed leftover (profiler daemon)", "t": time.strftime("%FT%TZ", time.gmtime())})
            att.fail = None
            rc = att.steps[-1]["rc"]
        return rc
    verdict_line, rc_final = None, 3
    L = lambda n: str(X1 / n)      # noqa: E731
    V = lambda n: str(V2 / n)      # noqa: E731  (pinned v2: run, logged)
    V3 = lambda n: str(HERE / n)   # noqa: E731  (v3: trace report, analyzer)
    try:
        wl.set_subreaper()
        pre = closure(a.seal)
        (out / "closure_pre.json").write_text(json.dumps(pre))
        if not pre["ok"]:
            raise RuntimeError("closure before start: " + pre["why"])
        (out / "MD5SUMS.pinned").write_text((HERE / "MD5SUMS").read_text())
        att.step("hw_receipt_q", [smi, "-q"], 40)
        att.step("hw_receipt_csv", [smi, "--query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit,persistence_mode,"
                                    "clocks_event_reasons.active", "--format=csv"], 20)
        r = subprocess.run([smi, "--query-gpu=clocks.sm,clocks.mem", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        (out / "clock_precondition.txt").write_text(r.stdout)
        got = [int(float(x)) for x in r.stdout.strip().split(",")]
        if got != [a.sm, a.mem]:
            raise RuntimeError(f"clock precondition: idle readback {got} != root-locked target {[a.sm, a.mem]}")
        steps = [
            ("build", [py, L("xp1_build.py"), str(out)], 120),
            ("warm", [py, V("xp1v2_run.py"), "--mode", "warm", "--so", str(out / "xp1.so"), "--out", str(out)], 240),
        ]
        for name, cmd, cap in steps:
            rc = att.step(name, cmd, cap)
            if att.fail or rc != 0:
                raise RuntimeError(f"{name} rc={rc} {att.fail or ''}")
        for b in (1, 2):
            rc = run(f"measure_B{b}", [py, V("xp1v2_logged.py"), str(out / f"smi_B{b}.csv"), smi, "--", py, V("xp1v2_run.py"), "--mode", "measure",
                                            "--so", str(out / "xp1.so"), "--out", str(out), "--block", str(b)], 360)
            if att.fail or rc != 0:
                raise RuntimeError(f"measure_B{b} rc={rc} {att.fail or ''}")
        rc = run("profile", [py, V("xp1v2_logged.py"), str(out / "smi_profile.csv"), smi, "--", a.nsys, "profile", "-t", "cuda", "--cuda-graph-trace=node",
                                  "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--force-overwrite", "true", "-o", str(out / "nsys_xp1v2"),
                                  py, V("xp1v2_run.py"), "--mode", "profile", "--so", str(out / "xp1.so"), "--out", str(out)], 300, True)
        if att.fail or rc != 0:
            raise RuntimeError(f"profile rc={rc} {att.fail or ''} (a missing profile is INVALID, not a verdict)")
        for name, cmd, cap in (("nsys_stats", [a.nsys, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--force-export", "true", "-o", str(out / "nsys"),
                                               str(out / "nsys_xp1v2.nsys-rep")], 120),
                               ("profile_report", [py, V3("xp1v3_nsys_report.py"), str(out)], 60)):
            rc = run(name, cmd, cap, tolerate_leftover=(name == "nsys_stats"))
            if att.fail or rc != 0:
                raise RuntimeError(f"{name} rc={rc} {att.fail or ''}")
        post = closure(a.seal)
        (out / "closure_post.json").write_text(json.dumps(post))
        rc = att.step("analyze", [py, V3("xp1v3_analyze.py"), str(out), "--sm", str(a.sm), "--mem", str(a.mem)], 60)
        if att.fail:
            raise RuntimeError(f"analyze: {att.fail}")
        lines = (out / "analyze.log").read_text().strip().splitlines()
        verdict_line = lines[-1] if lines else "XP1V3 INVALID analyzer printed nothing"
        rc_final = 0 if rc == 0 and verdict_line.startswith("XP1V3 VERDICT ALU9_") else 3
    except BaseException as e:  # noqa: BLE001
        verdict_line = f"XP1V3 INVALID attempt: {type(e).__name__}: {e}"
        rc_final = 3
    finally:
        left = wl.contain(att.events, "final")
        if left:
            verdict_line, rc_final = f"XP1V3 INVALID survivors after final containment {left}", 3
        if att.stop_sig:
            verdict_line, rc_final = f"XP1V3 INVALID signal {att.stop_sig}", 3
        (out / "launcher_receipt.json").write_text(json.dumps(
            {"verdict_line": verdict_line, "deadline_s": a.deadline, "elapsed_s": round(time.monotonic() - att.t0, 1), "steps": att.steps,
             "containment_events": att.events, "launcher_md5": wl.md5(__file__), "descendants_at_exit": wl.descendants()}, indent=1))
    print(f"{verdict_line} ({round(time.monotonic() - att.t0)}s, receipts in {out})", flush=True)
    sys.exit(rc_final)


if __name__ == "__main__":
    main()
