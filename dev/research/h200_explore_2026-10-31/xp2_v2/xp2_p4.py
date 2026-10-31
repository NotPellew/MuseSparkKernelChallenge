#!/usr/bin/env python3
"""XP2 v2 windowed P4 clock validity. A SCOPED, SEALED re-implementation of the rule in dev/research/timing_table/tools/p4_validity.py
(md5 d6ec8217f18e1d4a36edb2b3df0031a1, read 2026-10-31) with the two properties Sol's review F7 found missing:
  1. only samples INSIDE the clean-timing windows count (the driver writes each window's start/end using nvidia-smi's own timestamp clock);
  2. the clock must equal the root-locked, read-back pair (--expect-sm / --expect-mem), not merely be constant.
Rule over the BUSY samples (utilization > 0 %) inside the windows: SM clock == expected and constant, memory clock == expected and constant, no slowdown
bit (0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake, 0x200 board limit, 0x400 reliability); at least
MIN_BUSY busy samples in total, every window parses and has end > start. Anything else is INVALID / INSUFFICIENT; nothing is re-interpreted.

  python3 xp2_p4.py SMI.csv --window clean_window_B1.json --expect-sm 1830 --expect-mem 3201 [--json OUT]
exit 0 VALID, 1 INVALID, 2 INSUFFICIENT, 3 usage / unreadable window file.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

SLOW = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
        0x200: "board_limit", 0x400: "reliability"}
MIN_BUSY = 30
FMT = "%Y/%m/%d %H:%M:%S.%f"


def ts(x):
    return datetime.strptime(x.strip(), FMT)


def parse(path):
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = [x.strip() for x in line.split(",")]
        mhz = [x for x in p if x.endswith("MHz")]
        hexs = [x for x in p if x.lower().startswith("0x")]
        pct = [x for x in p if x.endswith("%")]
        if len(p) < 2 or len(mhz) < 2 or not hexs or not pct:
            continue
        try:
            rows.append((ts(p[0]), float(mhz[0].split()[0]), float(mhz[1].split()[0]), int(hexs[0], 16), float(pct[0].split()[0])))
        except ValueError:
            continue
    return rows


def verdict(rows, windows, esm, emem):
    out = {"n": len(rows), "windows": len(windows)}
    spans = []
    for w in windows:
        try:
            a, b = ts(w["start"]), ts(w["end"])
        except Exception:  # noqa: BLE001
            out.update(verdict="INVALID", reason=f"window {w.get('cell')}: unparsable start/end {w.get('start')!r} {w.get('end')!r}")
            return out
        if not b > a:
            out.update(verdict="INVALID", reason=f"window {w.get('cell')}: end <= start")
            return out
        spans.append((a, b))
    inside = [r for r in rows if any(a <= r[0] <= b for a, b in spans)]
    busy = [r for r in inside if r[4] > 0]
    out.update(n_inside=len(inside), n_busy=len(busy))
    if len(busy) < MIN_BUSY:
        out.update(verdict="INSUFFICIENT", reason=f"{len(busy)} busy samples inside the clean windows (< {MIN_BUSY})")
        return out
    sm, mem = [r[1] for r in busy], [r[2] for r in busy]
    bits = {}
    for r in busy:
        for b, name in SLOW.items():
            if r[3] & b:
                bits[name] = bits.get(name, 0) + 1
    out.update(sm_min=min(sm), sm_max=max(sm), mem_min=min(mem), mem_max=max(mem), slowdown_samples=bits)
    why = []
    if min(sm) != max(sm):
        why.append(f"SM clock not constant ({min(sm):g}-{max(sm):g} MHz)")
    elif esm is not None and min(sm) != esm:
        why.append(f"SM clock {min(sm):g} != expected locked {esm:g} MHz")
    if min(mem) != max(mem):
        why.append(f"memory clock not constant ({min(mem):g}-{max(mem):g} MHz)")
    elif emem is not None and min(mem) != emem:
        why.append(f"memory clock {min(mem):g} != expected locked {emem:g} MHz")
    if bits:
        why.append("slowdown bits: " + ", ".join(f"{k} {v}/{len(busy)}" for k, v in sorted(bits.items())))
    out["verdict"] = "INVALID" if why else "VALID"
    out["reason"] = "; ".join(why) if why else f"SM {min(sm):g} / mem {min(mem):g} MHz as locked, constant, no slowdown bits, {len(busy)} busy samples in windows"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("smi")
    ap.add_argument("--window", required=True)
    ap.add_argument("--expect-sm", type=float)
    ap.add_argument("--expect-mem", type=float)
    ap.add_argument("--json")
    a = ap.parse_args()
    try:
        wins = json.loads(Path(a.window).read_text())["windows"]
        rows = parse(a.smi)
    except Exception as e:  # noqa: BLE001
        print(f"XP2 P4 unreadable input: {e}")
        sys.exit(3)
    if not wins:
        print("XP2 P4 INVALID: no windows")
        sys.exit(1)
    v = verdict(rows, wins, a.expect_sm, a.expect_mem)
    v["file"] = a.smi
    print(f"{v['verdict']:12s} busy-in-windows {v.get('n_busy', 0)}  {v['reason']}  [{a.smi}]")
    if a.json:
        Path(a.json).write_text(json.dumps({"rule": "xp2 windowed P4", "min_busy": MIN_BUSY, "expect_sm": a.expect_sm,
                                            "expect_mem": a.expect_mem, "logs": [v]}, indent=1))
    sys.exit({"VALID": 0, "INVALID": 1, "INSUFFICIENT": 2}[v["verdict"]])


if __name__ == "__main__":
    main()
