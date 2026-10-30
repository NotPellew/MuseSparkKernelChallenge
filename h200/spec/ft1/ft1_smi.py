"""FT-1 P4 (CPU): the nvidia-smi 100 ms log of every pass -> busy-only clocks and throttle fractions.

Logger columns (ft1.sh): timestamp, clocks.sm, clocks.mem, clocks_event_reasons.active, utilization.gpu, power.draw,
temperature.gpu. Busy = utilization.gpu >= 50 %. Reasons bitmask (NVML): 0x1 GpuIdle, 0x2 ApplicationsClocksSetting,
0x4 SwPowerCap, 0x8 HwSlowdown, 0x20 SwThermalSlowdown, 0x40 HwThermalSlowdown, 0x80 HwPowerBrakeSlowdown.
Pre-registered: a pass whose busy samples show SwPowerCap in > 10 % of samples, or a busy SM clock median < 1800 MHz,
is flagged CLOCK-PERTURBED (its absolute us carry the clock; ratios within the same process stay valid).
"""
from __future__ import annotations

import csv
import statistics as st
from datetime import datetime

BITS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "power_brake"}


def _f(x):
    try:
        return float(str(x).strip().split()[0])
    except (ValueError, IndexError):
        return None


def read(path, t0=None, t1=None) -> list[dict]:
    out = []
    with open(path, newline="") as fh:
        for r in csv.reader(fh):
            if len(r) < 5 or not r[0].strip()[:4].isdigit():
                continue
            try:
                ts = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                continue
            if (t0 is not None and ts < t0) or (t1 is not None and ts > t1):
                continue
            try:
                bits = int(r[3].strip(), 16)
            except ValueError:
                bits = None
            out.append({"ts": ts, "sm": _f(r[1]), "mem": _f(r[2]), "bits": bits, "util": _f(r[4]),
                        "power": _f(r[5]) if len(r) > 5 else None, "temp": _f(r[6]) if len(r) > 6 else None})
    return out


def summary(samples: list[dict]) -> dict:
    busy = [s for s in samples if s["util"] is not None and s["util"] >= 50 and s["sm"] is not None]
    act = [s for s in samples if s["util"] is not None and s["util"] > 0 and s["sm"] is not None]
    d = {"samples": len(samples), "busy": len(busy), "active": len(act)}
    if act:   # util > 0 (profiler passes are rarely >= 50 % busy): reported, not gated
        d["active_sm_median"] = st.median(s["sm"] for s in act)
        d["active_sm_min"] = min(s["sm"] for s in act)
        d["active_sw_power_cap_frac"] = sum(1 for s in act if s["bits"] is not None and s["bits"] & 0x4) / len(act)
    if busy:
        sm = sorted(s["sm"] for s in busy)
        d.update(sm_median=st.median(sm), sm_min=sm[0], sm_p10=sm[len(sm) // 10],
                 power_median=st.median(s["power"] for s in busy if s["power"] is not None) if any(s["power"] for s in busy) else None)
        for b, n in BITS.items():
            d[n + "_frac"] = sum(1 for s in busy if s["bits"] is not None and s["bits"] & b) / len(busy)
        d["clock_perturbed"] = d["sw_power_cap_frac"] > 0.10 or d["sm_median"] < 1800
    return d
