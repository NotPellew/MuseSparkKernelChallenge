#!/usr/bin/env python3
"""B2 controls (Sol's ev1 QA) on box/ev1_mem.py's REAL sampler code, driven by a deterministic modelled provider (CPU only,
no torch, no GPU; Sol's review_probes.py method). Not a CUDA measurement.
  T1 Sol's control: an allocation pulse that lives between two samples is NOT seen (sampled maximum 100 B against a
     modelled 5,000,000,100-B peak). ev2 does not hide this: the interval stays 0.05 s, and the record names it a
     sampled maximum (no "nvml_max" / "peak" key), which the scorer never judges and backs with "non-torch true peaks
     INCOMPLETE" (tests/fixtures_mem_score.py M1b)
  T2 failed samples are counted (ev1 dropped them silently): two failing reads -> errors 2, samples 1
  T3 a phase whose samples all fail records errors and no sample, so the scorer's sampler-health rule refuses it
  T4 source: the torch measures are the allocator's true peaks: begin() resets the peak stats per phase, P2 keeps the
     maximum of its per-layer peaks, and snap() reads max_memory_allocated / max_memory_reserved
  python3 -I -B serving/m0e_20261112_ev3/tests/test_meter.py"""
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parent
spec = importlib.util.spec_from_file_location("ev1_mem", EV / "box/ev1_mem.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


class Wait:
    def __init__(self, n):
        self.count, self.n = 0, n

    def wait(self, interval):
        assert interval == 0.05
        self.count += 1
        return self.count > self.n


class Lock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def meter(used, n):
    m = object.__new__(mod.Meter)
    m.nv, m.phase, m.stats, m.stop, m.lock, m.used = object(), "P2", {}, Wait(n), Lock(), used
    return m


def main() -> int:
    m = meter(lambda: (100, 1), 2)   # the modelled pulse (10..20 ms) has gone before the first sample at 50 ms
    m._run()
    check("T1 a pulse between samples is not seen: sampled maximum 100 B (the modelled peak is 5,000,000,100 B); the interval "
          "stays 0.05 s", m.stats["P2"]["max"] == 100 and mod.SAMPLE_S == 0.05, m.stats)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] in (2, 3):
            raise RuntimeError("NVML read failed")
        return (200, 1)

    m = meter(flaky, 3)
    m._run()
    check("T2 two failed reads of three are counted: errors 2, samples 1 (ev1 dropped them silently)",
          m.stats["P2"]["errors"] == 2 and m.stats["P2"]["samples"] == 1, m.stats)
    m = meter(lambda: (_ for _ in ()).throw(RuntimeError("down")), 2)
    m._run()
    check("T3 every read failing: errors 2, samples 0 (the scorer refuses the phase)",
          m.stats["P2"]["errors"] == 2 and m.stats["P2"]["samples"] == 0, m.stats)
    src = (EV / "box/ev1_mem.py").read_text()
    snap = src[src.index("    def snap(self"):src.index("    def done(self)")]
    begin = src[src.index("    def begin(self"):src.index("    def snap(self")]
    check("T4 source: begin() resets torch's peak stats per phase; snap() reads max_memory_allocated / max_memory_reserved; "
          "P2 keeps the maximum of its per-layer peaks; no NVML key is named a peak or plain max",
          "reset_peak_memory_stats()" in begin and "max_memory_allocated()" in snap and "max_memory_reserved()" in snap
          and "p2_peak_alloc, p2_peak_res = max(p2_peak_alloc, pa), max(p2_peak_res, pr)" in src
          and '"nvml_sampled_max"' in snap and '"nvml_sampled_min"' in snap and not re.search(r'"nvml_(max|min|peak)"', src))
    n = sum(RESULTS)
    print(f"EV2_METER_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
