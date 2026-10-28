#!/usr/bin/env python3
"""E18 - does the H200 hold 1.98 GHz while a decode-layer graph replays in a loop?

Hypothesis
  Some kernel mixes pull the SM clock / power envelope down (or trip a throttle reason), which would
  explain part of the 1.45 % CV on our side of the decode board. If a mix sustains a higher clock at
  the same event time, prefer it; if nothing dips, the clock is not the noise source.

Measured, one file per process (decode prepare holds >100 GiB, so two files never share a process)
  * prepare() + capture of ONE decode shape as a CUDA graph, exactly as the judge runs it;
  * two replay modes:
      judge - the board's rhythm: 300 us spin gate + 256 MB cold-L2 flush before every replay
              (duty cycle ~30 %, a low-power gate between replays);
      hot   - back-to-back replays, no gate/flush (the sustained, worst-case power draw);
  * `nvidia-smi --query-gpu=timestamp,clocks.current.sm,clocks.current.memory,power.draw,
    temperature.gpu,utilization.gpu,clocks_throttle_reasons.active -lms 100` runs for the whole
    measurement (one process, no per-sample fork);
  * replays/s and mean replay latency per mode, so a clock drop can be attributed to a duty cycle.

Decision this informs
  * either file dropping below ~1.98 GHz, or a throttle bit set -> the noise ledger gets a cause and
    a kernel mix that holds clocks is preferred on ties;
  * no dip in either mode -> close the "clock/power explains our CV" branch; noise work moves to
    graph replay / memory placement (which is where the ledger points anyway).

usage
  python3 h200/spec/e18-clock-power/e18_clock_power.py --file problems/decode_layer/cand_o11a_cz_frozen.py
  python3 h200/spec/e18-clock-power/e18_clock_power.py --report h200/results/spec/e18-clock-power
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

H200 = Path(__file__).resolve().parents[2]
REPO = H200.parent
sys.path.insert(0, str(H200))

QUERY = ("timestamp,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,"
         "utilization.gpu,clocks_throttle_reasons.active")
LOCK_MHZ = 1980.0


# --------------------------------------------------------------------------------------------- nvidia-smi
def clock_probe() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.applications.sm,clocks.max.sm,power.limit,"
                                              "power.max_limit,temperature.gpu,persistence_mode",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        vals = [v.strip() for v in out.stdout.strip().splitlines()[0].split(",")]
        return {"applications_sm_mhz": vals[0], "max_sm_mhz": vals[1], "power_limit_w": vals[2],
                "power_max_limit_w": vals[3], "temperature_c": vals[4], "persistence": vals[5],
                "raw": out.stdout.strip()}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


class Sampler:
    """nvidia-smi sampling in its own process group so it can never outlive the job."""

    def __init__(self, path: Path, interval_ms: int):
        self.path = path
        self.interval_ms = interval_ms
        self.proc: subprocess.Popen | None = None
        self.fh = None

    def start(self):
        self.fh = open(self.path, "w")
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits",
             "-lms", str(self.interval_ms)],
            stdout=self.fh, stderr=subprocess.STDOUT)
        time.sleep(0.3)  # let it print the first sample

    def stop(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10)
            self.proc = None
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def _num(txt: str):
    t = txt.strip()
    try:
        return float(t)
    except ValueError:
        return None


def parse_samples(path: Path) -> dict:
    sm, mem, pw, temp, util, thr = [], [], [], [], [], {}
    rows = 0
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                continue
            rows += 1
            for dst, val in ((sm, parts[1]), (mem, parts[2]), (pw, parts[3]), (temp, parts[4]), (util, parts[5])):
                v = _num(val)
                if v is not None:
                    dst.append(v)
            t = parts[6]
            thr[t] = thr.get(t, 0) + 1

    def q(vals, frac):
        if not vals:
            return None
        s = sorted(vals)
        return s[min(len(s) - 1, max(0, int(frac * (len(s) - 1))))]

    n = len(sm)
    out = {"samples": rows, "sm_clock": {"n": n, "min": min(sm) if sm else None, "p05": q(sm, 0.05),
                                         "p50": q(sm, 0.50), "p95": q(sm, 0.95), "max": max(sm) if sm else None,
                                         "mean": round(statistics.fmean(sm), 1) if sm else None},
           "frac_below_1980": round(sum(1 for v in sm if v < LOCK_MHZ - 1) / n, 4) if n else None,
           "frac_below_1950": round(sum(1 for v in sm if v < 1950) / n, 4) if n else None,
           "power_w": {"p50": q(pw, 0.50), "p95": q(pw, 0.95), "max": max(pw) if pw else None,
                       "mean": round(statistics.fmean(pw), 1) if pw else None},
           "mem_clock_mhz": {"min": min(mem) if mem else None, "p50": q(mem, 0.50), "max": max(mem) if mem else None},
           "temp_c_max": max(temp) if temp else None,
           "util_pct_mean": round(statistics.fmean(util), 1) if util else None,
           "throttle_reasons": thr}
    return out


# --------------------------------------------------------------------------------------------- measurement
def measure(g, timer, torch, mode: str, seconds: float, out_dir: Path, sample_ms: int, label: str = "") -> dict:
    csv = out_dir / f"nvidia-smi_{label}_{mode}.csv"
    s = Sampler(csv, sample_ms)
    t0 = time.perf_counter()
    n = 0
    lat = []
    s.start()
    try:
        if mode == "judge":
            while time.perf_counter() - t0 < seconds:
                lat.append(timer.time_graph(g))
                n += 1
        else:
            while time.perf_counter() - t0 < seconds:
                g.replay()
                n += 1
                if n % 64 == 0:
                    torch.cuda.synchronize()
            torch.cuda.synchronize()
    finally:
        s.stop()
    wall = time.perf_counter() - t0
    if lat:
        lat_us = {"mean": round(statistics.fmean(lat) / 1e3, 2), "p50": round(statistics.median(lat) / 1e3, 2)}
    else:
        lat_us = {"mean": round(wall / max(n, 1) * 1e6, 2), "p50": None}
    res = {"mode": mode, "seconds": round(wall, 2), "replays": n,
           "replays_per_s": round(n / wall, 1), "replay_us": lat_us,
           "duty_cycle_pct": round(100 * n * (lat_us["mean"] or 0) * 1e-6 / wall, 1)}
    res.update(parse_samples(csv))
    return res


def run_one(args) -> int:
    import torch
    import replica_core as rc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = (REPO / args.file).resolve() if not Path(args.file).is_absolute() else Path(args.file)
    doc = {"label": args.label or path.stem, "file": str(path), "problem": args.problem, "index": args.index,
           "seconds": {"judge": args.judge_seconds, "hot": args.hot_seconds},
           "sample_ms": args.sample_ms, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "clock_lock": clock_probe(), "modes": {}, "status": "running"}
    jp = out / f"e18_{doc['label']}.json"
    t_start = time.time()

    def checkpoint():
        jp.write_text(json.dumps(doc, indent=1, default=str))

    checkpoint()
    # a SIGTERM from the job timeout must still leave the JSON behind (status + whatever was measured)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    try:
        env = rc.gpu_env()
        doc["gpu"] = env
        small = env["mem_gb"] < 40
        prob = rc.Problem(args.problem, small_weights=small)
        print(f"[e18] {doc['label']}: generating weights ...", flush=True)
        weights = prob.make_weights(prob.scored()) if prob.has_weights else None
        torch.cuda.synchronize()
        print(f"[e18] {doc['label']}: import + prepare of {path.name} (vjeux decode prepare ~331 s) ...",
              flush=True)
        side = rc.Side("submission", path, "submission", prob, weights, rc.sandbox_dir("okc_e18_"),
                       clone_weights=False)
        doc.update(import_s=round(side.import_s, 1), prepare_s=round(side.prepare_s, 1))
        print(f"[e18] {doc['label']}: import {side.import_s:.1f}s prepare {side.prepare_s:.1f}s "
              f"(elapsed {time.time() - t_start:.0f}s)", flush=True)
        case = prob.scored()[args.index]
        lab = rc.case_label(case)
        doc["shape"] = lab
        data = prob.make_input(case, rc.stable_seed(lab), weights)
        timer = rc.Timer(flush_mb=256, gate_us=300.0, order="gate_flush", kind="read")
        print(f"[e18] {doc['label']}: shape {lab}", flush=True)
        g, _ = rc.capture(lambda: side.call(data))
        g.replay()
        torch.cuda.synchronize()
        for mode, secs in (("judge", args.judge_seconds), ("hot", args.hot_seconds)):
            if secs <= 0:
                continue
            if time.time() - t_start > args.max_s:
                doc["modes"][mode] = {"status": "skipped", "why": f"wall budget {args.max_s}s reached"}
                print(f"[e18] {doc['label']}: {mode} skipped (budget)", flush=True)
                continue
            res = measure(g, timer, torch, mode, secs, out, args.sample_ms, doc["label"])
            doc["modes"][mode] = res
            clk = res["sm_clock"]
            print(f"[e18] {doc['label']} {mode:<5}: {res['replays']} replays in {res['seconds']}s "
                  f"({res['replays_per_s']}/s, duty {res['duty_cycle_pct']}%)  "
                  f"sm {clk['min']}-{clk['p50']}-{clk['max']} MHz  below1980 {res['frac_below_1980']}  "
                  f"power {res['power_w']['p50']}/{res['power_w']['max']} W  temp {res['temp_c_max']}C", flush=True)
            checkpoint()
        doc["status"] = "ok"
    except BaseException as e:  # noqa: BLE001
        doc["status"] = "failed"
        doc["error"] = f"{type(e).__name__}: {e}"[:1500]
        print(f"[e18] {doc['label']}: FAILED {doc['error'][:400]}", flush=True)
    doc["wall_s"] = round(time.time() - t_start, 1)
    checkpoint()
    print(f"[e18] wrote {jp}", flush=True)
    return 0


def report(d: Path) -> int:
    files = sorted(d.glob("e18_*.json"))
    if not files:
        print(f"[e18] no e18_*.json in {d}")
        return 1
    print(f"{'label':<16} {'mode':<6} {'replays/s':>9} {'duty%':>6} {'sm min':>7} {'sm p50':>7} {'sm max':>7} "
          f"{'<1980':>6} {'P p50':>6} {'P max':>6} {'Tmax':>5} throttle")
    any_dip = False
    for f in files:
        doc = json.loads(f.read_text())
        if doc.get("status") != "ok":
            print(f"{doc.get('label', f.stem):<16} {doc.get('status'):<6} {str(doc.get('error', ''))[:90]}")
            continue
        for mode, r in doc.get("modes", {}).items():
            if "sm_clock" not in r:
                print(f"{doc['label']:<16} {mode:<6} {r.get('status', '?')}")
                continue
            c = r["sm_clock"]
            dip = (r["frac_below_1980"] or 0) > 0.01
            any_dip = any_dip or dip
            thr = ",".join(k for k in r["throttle_reasons"] if k not in ("0x0000000000000000", "0x0"))
            print(f"{doc['label']:<16} {mode:<6} {r['replays_per_s']:>9} {r['duty_cycle_pct']:>6} "
                  f"{c['min']:>7} {c['p50']:>7} {c['max']:>7} {100 * (r['frac_below_1980'] or 0):>5.1f}% "
                  f"{r['power_w']['p50']:>6} {r['power_w']['max']:>6} {r['temp_c_max']:>5} {thr}")
    print(f"\n[e18] any mode with >1% of samples below {LOCK_MHZ:.0f} MHz: {'YES' if any_dip else 'NO'}")
    print("[e18] verdict inputs: a dip in 'hot' only -> power/thermal headroom; a dip in 'judge' only -> "
          "the gate/flush rhythm; no dip anywhere -> clock is not the noise source.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--problem", default="decode")
    ap.add_argument("--index", type=int, default=2, help="scored shape index (2 = batch 16 sliding)")
    ap.add_argument("--judge-seconds", type=float, default=40.0)
    ap.add_argument("--hot-seconds", type=float, default=20.0)
    ap.add_argument("--sample-ms", type=int, default=100)
    ap.add_argument("--max-s", type=float, default=780.0, help="stop starting new modes after this wall time")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent.parent
                                         / "results/spec/e18-clock-power"))
    ap.add_argument("--report", default=None, help="print the table for a results directory and exit")
    args = ap.parse_args(argv)
    if args.report:
        return report(Path(args.report))
    if not args.file:
        ap.error("--file is required (or --report DIR)")
    return run_one(args)


if __name__ == "__main__":
    raise SystemExit(main())
