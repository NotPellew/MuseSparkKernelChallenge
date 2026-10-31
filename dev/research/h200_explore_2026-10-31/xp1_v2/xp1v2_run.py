#!/usr/bin/env python3
"""XP1 v2 GPU driver (warm / measure / profile). Reuses the PINNED v1 gates (Rig, SASS gate, GPU emulation check, per-arm numerics that passed on the
H200 in job 0766) and replaces only the timing, with: the corrected flush, a null-node-graph baseline (before / mid / after), raw GROSS samples kept,
process receipts (loaded .so md5, full SASS text, twin instruction-body identity) and epoch windows for the clock check.

  --mode warm      throwaway process after build: all gates + a short timing that proves the timer/null graph/empty graph work
  --mode measure   --block 1|2 : clean unprofiled CUDA-graph timing, 100 reps x 90 arms x 6 sizes
  --mode profile   run under `nsys profile`: gates + numerics (busy lead-in for the clock log) + the fixed 384-replay H1 schedule
Fail-stop, exit 3 on any gate failure; no reroll."""
from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp1v2_common as c  # noqa: E402

x1, xc = c.x1, c.xc


def gates(so: Path, out: Path, tag: str):
    """Everything v1 gated, plus: full SASS text saved from the loaded .so, twin instruction bodies identical, .so identity receipt."""
    rig = x1.Rig(so)
    x1.check_arms_static(rig)
    if [a["name"] for a in rig.arms] != c.ARM_NAMES and sorted(a["name"] for a in rig.arms) != sorted(c.ARM_NAMES):
        x1.fail("loaded arm inventory differs from the fixed 90-arm set")
    text = xc.sass_text(so)
    (out / f"sass_full_{tag}.txt").write_text(text)
    sg = x1.sass_gate(text, rig.arms)
    xc.dump(out / f"sass_gate_{tag}.json", sg)
    if not sg["pass"]:
        x1.fail("SASS gate: " + "; ".join(sg["errors"][:6]))
    te = c.twin_body_errors(text)
    if te:
        x1.fail("A/A twin instruction bodies: " + "; ".join(te))
    maps = [l for l in open("/proc/self/maps") if str(so.resolve()) in l]
    rec = {"tag": tag, "so": str(so), "so_md5_at_load": xc.md5_file(so), "sass_full_md5": hashlib.md5(text.encode()).hexdigest(),
           "mapped_in_process": bool(maps), "torch": rig.torch.__version__, "sms": rig.sms, "pid": __import__("os").getpid(),
           "t_process_start": time.time()}
    return rig, rec


def timing(rig, src, reps: int, block: int, warm_rounds=3):
    torch = rig.torch
    timer = c.Timer2()
    part = torch.zeros(rig.sms * 16, dtype=torch.int32, device="cuda")
    gnull = c.null_node_graph(rig, src, part)
    gempty, empty_err = c.empty_graph(torch)

    def try_empty(n):                              # informational only: a node-less graph may be unsupported at capture or replay
        nonlocal gempty, empty_err
        if gempty is None:
            return None
        try:
            return [timer.time_graph(gempty) for _ in range(n)]
        except Exception as e:  # noqa: BLE001
            gempty, empty_err = None, f"replay failed: {type(e).__name__}: {e}"
            return None

    def base(n):
        return [timer.time_graph(gnull) for _ in range(n)]

    for _ in range(5):
        timer.time_graph(gnull)
    t_start = time.time()
    b_before = base(c.BASE_BEFORE)
    empty_before = try_empty(30)
    G = {}
    for sname, nb in c.SIZES:
        for a in rig.arms:
            part_a = torch.zeros(rig.sms * 16, dtype=torch.int32, device="cuda")
            rig.launch(a, src, nb // 16, part_a)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rig.launch(a, src, nb // 16, part_a)
            G[(sname, a["name"])] = (g, part_a)
    names = [a["name"] for a in rig.arms]
    sizes, b_mid = {}, {}
    for sname, nb in c.SIZES:
        raw = {n: [] for n in names}
        for r in range(-warm_rounds, reps):
            order = names if (r + block) % 2 == 0 else names[::-1]
            for n in order:
                t = timer.time_graph(G[(sname, n)][0])
                if r >= 0:
                    raw[n].append(t)
        sizes[sname] = {"bytes": nb, "gross_us": raw}
        b_mid[sname] = base(c.BASE_MID)
        print(f"[xp1v2 B{block}] {sname}: U4 control gross median {statistics.median(raw['U4_N0_M0']):.2f} us", flush=True)
    b_after = base(c.BASE_BEFORE)
    empty_after = try_empty(30)
    return {"sizes": sizes, "reps": reps, "block": block,
            "baseline_null_node_us": {"before": b_before, "mid": b_mid, "after": b_after},
            "baseline_empty_graph_us": {"before": empty_before, "after": empty_after, "unavailable": empty_err},
            "window": {"t0": t_start, "t1": time.time()}}


def profile(rig, src, out: Path):
    torch = rig.torch
    timer = c.Timer2()
    by = {a["name"]: a for a in rig.arms}
    G = {}
    for sname, nb in c.SIZES:
        if sname not in c.H1_SIZES:
            continue
        for ar in c.PROFILE_ARMS:
            a = by[x1.aname(*ar)]
            part = torch.zeros(rig.sms * 16, dtype=torch.int32, device="cuda")
            rig.launch(a, src, nb // 16, part)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rig.launch(a, src, nb // 16, part)
            G[(sname, a["name"])] = (g, part)
    for k in G:                                   # warm replays outside the profiled range
        timer.time_graph(G[k][0])
    sched = c.profile_schedule()
    done = []
    torch.cuda.synchronize()
    t0 = time.time()
    torch.cuda.profiler.start()
    for e in sched:
        timer.flush_l2()
        G[(e["size"], e["arm"])][0].replay()
        done.append(e)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    t1 = time.time()
    xc.dump(out / "profile_executed.json", {"events": done, "window": {"t0": t0, "t1": t1},
                                            "grids": {n: by[n]["grid"] for n in {e["arm"] for e in sched}}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["warm", "measure", "profile"])
    ap.add_argument("--so", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--reps", type=int, default=c.REPS)
    a = ap.parse_args()
    out, so = Path(a.out), Path(a.so)
    tag = {"warm": "warm", "measure": f"B{a.block}", "profile": "profile"}[a.mode]
    try:
        rig, rec = gates(so, out, tag)
        src = x1.make_src(rig)
        em = x1.emulation_check(rig)
        t_num0 = time.time()
        x1.numerics_all(rig, src, out, tag)           # writes numerics_<tag>.json (545 rows) - same process as the timing
        rec["window_numerics"] = {"t0": t_num0, "t1": time.time()}
        rec["emulation"] = em
        if a.mode == "warm":
            t = timing(rig, src, reps=8, block=0, warm_rounds=1)
            xc.dump(out / "warm_timing_v2.json", t)
            xc.dump(out / "arm_info.json", {"arms": rig.arms, "sms": rig.sms, "emulation": em})
        elif a.mode == "measure":
            if (out / f"raw_B{a.block}.json").exists():
                x1.fail(f"raw_B{a.block}.json exists")
            t = timing(rig, src, reps=a.reps, block=a.block)
            t["arms"] = rig.arms
            t["so_md5"] = xc.md5_file(so)
            xc.dump(out / f"raw_B{a.block}.json", t)
            rec["window_timing"] = t["window"]
        else:
            profile(rig, src, out)
        rec["t_process_end"] = time.time()
        xc.dump(out / f"proc_{tag}.json", rec)
        print(f"XP1V2 {a.mode.upper()} {tag} OK", flush=True)
    except x1.Gate as e:
        print(f"XP1V2 INVALID {e}", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
