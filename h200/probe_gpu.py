#!/usr/bin/env python3
"""P0 GPU calibration: how close is this box to the judge's H200 at the microbenchmark level?

Measures (cold L2, CUDA-graph replays, event-timed, the replica's Timer) and compares with what the judge
reported (okc JSON replay_overhead, h200_lab RESULTS.md):
  one / two tiny-kernel graphs and overhead = 2*one - two  (judge ~5.18 / 6.30 / 4.06 us), with and without gate
  512 MB L2 flush read time (judge lab 126 us), torch copy_ bandwidth (4.33 TB/s), cold vs warm 32 MB read
  SM / memory clocks, power and throttle reasons while a compute-spin and a copy loop run (nvidia-smi)
usage: python h200/probe_gpu.py --out results/<stamp>/probe_gpu.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replica_core as rc  # noqa: E402


def smi_sample(fields="clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active") -> str:
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception as e:  # noqa: BLE001
        return f"err {e}"


def under_load(torch, work, seconds=2.0) -> list[str]:
    """Run `work` repeatedly for ~seconds on the GPU while sampling nvidia-smi from a thread."""
    samples, stop = [], threading.Event()

    def sampler():
        time.sleep(0.5)
        while not stop.is_set():
            samples.append(smi_sample())
            time.sleep(0.4)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.time()
    while time.time() - t0 < seconds:
        work()
        torch.cuda.synchronize()
    stop.set()
    th.join(timeout=5)
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=60)
    args = ap.parse_args()
    import torch
    res = {"env": rc.gpu_env(), "judge": rc.JUDGE_FACTS}
    timer = rc.Timer(flush_mb=512, gate_us=300)
    res["cycles_per_us"] = timer.cycles_per_us

    def metric(k, v, judge=None):
        res[k] = v
        print(f"METRIC {k}={v:.3f}" + (f"  (judge {judge})" if judge is not None else ""), flush=True)

    ov = timer.overhead(args.reps, gate=True)
    metric("one_us_gate", ov["one_ns"] / 1e3, 5.18)
    metric("two_us_gate", ov["two_ns"] / 1e3, 6.30)
    metric("overhead_us_gate", ov["overhead_ns"] / 1e3, 4.06)
    ov2 = timer.overhead(args.reps, gate=False)
    metric("one_us_nogate", ov2["one_ns"] / 1e3)
    metric("overhead_us_nogate", ov2["overhead_ns"] / 1e3)

    # flush itself
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(20):
        torch.cuda._sleep(timer.gate_cycles)
        s.record()
        timer.flush()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    metric("flush_512mb_us", statistics.median(ts), 126)
    metric("flush_tbps", 512 * 2 ** 20 / (statistics.median(ts) * 1e-6) / 1e12)

    # copy bandwidth (1 GB -> 1 GB), cold
    a = torch.empty(1 << 28, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    g, _ = rc.capture(lambda: b.copy_(a), warmup=1)
    t = statistics.median([timer.time_graph(g) for _ in range(10)])
    metric("copy_1gb_tbps", 2 * a.numel() * 4 / (t * 1e-9) / 1e12, 4.33)
    del g

    # cold vs warm 32 MB read
    x = torch.ones(8 << 20, dtype=torch.float32, device="cuda")
    sink = torch.empty((), device="cuda")
    g, _ = rc.capture(lambda: torch.sum(x, dim=0, out=sink), warmup=1)
    cold = statistics.median([timer.time_graph(g, flush=True) for _ in range(20)])
    warm = statistics.median([timer.time_graph(g, flush=False) for _ in range(20)])
    metric("read32mb_cold_us", cold / 1e3)
    metric("read32mb_warm_us", warm / 1e3)
    del g

    # clocks under a compute spin and under a copy loop
    res["smi_idle"] = smi_sample()
    res["smi_spin"] = under_load(torch, lambda: torch.cuda._sleep(int(50_000 * timer.cycles_per_us)))
    res["smi_copy"] = under_load(torch, lambda: [b.copy_(a) for _ in range(20)])
    print("smi idle :", res["smi_idle"])
    print("smi spin :", res["smi_spin"][:4])
    print("smi copy :", res["smi_copy"][:4])
    try:
        sm_spin = [float(v.split(",")[0].split()[0]) for v in res["smi_spin"]]
        sm_copy = [float(v.split(",")[0].split()[0]) for v in res["smi_copy"]]
        metric("sm_mhz_spin", statistics.median(sm_spin), 1980)
        metric("sm_mhz_copy", statistics.median(sm_copy), 1980)
    except Exception:  # noqa: BLE001
        pass
    res["verdict"] = {
        "overhead_close": abs(res["overhead_us_gate"] - 4.06) < 0.6,
        "flush_close": abs(res["flush_512mb_us"] - 126) < 25,
        "copy_close": abs(res["copy_1gb_tbps"] - 4.33) < 0.4,
    }
    print("VERDICT", json.dumps(res["verdict"]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
