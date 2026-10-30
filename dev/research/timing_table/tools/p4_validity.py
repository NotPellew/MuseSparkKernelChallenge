#!/usr/bin/env python3
"""P4 clock validity of a timing job (PRE-REGISTERED 2026-10-31 ~00:55 CET, before any window-B result was read; KernelLab 31h).

Window B part 2 ran without a clock gate (the gate's 1980 target never passes on this flat-1830 box), so each timing job's
own nvidia-smi 100 ms log decides whether its numbers count. Rule, over the job's BUSY samples (utilization > 0 %: any
kernel activity in the sample window; MEASURED on window A's C7 logs that clean-timing jobs rarely reach 50 % at 100 ms
sampling (clk_time.csv: 2 of 138 samples >= 50 %, 20 samples > 0), so a 50 % cut would leave every timing job INSUFFICIENT;
the >= 50 % count is printed alongside for serving-like jobs):
  VALID       SM clock min == max, memory clock min == max, and no slowdown bit in any busy sample:
              0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake,
              0x200 board limit, 0x400 reliability. (0x1 idle, 0x2 app-clock setting, 0x100 display are not slowdowns.)
  INVALID     any of the above fails: the job's numbers are marked INVALID in the table, never re-interpreted, and the
              job goes to the window-C rerun list
  INSUFFICIENT fewer than 10 busy samples (1 s): reported, not counted as VALID
The expected SM clock on this box is 1830 MHz (reported, not a condition: min == max is). Applies to the TIMING passes
(A/B, P1, P1s stamps, P2 nsys, floors, FT-2 P1 / P2, phase `times`); ncu-pass logs are reported but never gate anything
(ncu numbers are never time; the base-clock subset is INVALID here by design). Columns are found by unit
(MHz / 0x / % / W), so the floors job's (power before utilization) and FT-1's (+ temperature) logs read the same.

  python3 dev/research/timing_table/tools/p4_validity.py FILE_OR_DIR [...] [--json OUT]
Prints one line per log: VERDICT n_busy sm_min..sm_max mem_min..mem_max bits; a directory = every *.csv under it whose
lines look like P4 samples (clk_*.csv, smi*.csv).
"""
import argparse
import json
import sys
from pathlib import Path

SLOW = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake",
        0x200: "board_limit", 0x400: "reliability"}
MIN_BUSY = 10
MIN_UTIL = 0.0   # busy = util > MIN_UTIL
HI_UTIL = 50.0


def parse(path):
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = [x.strip() for x in line.split(",")]
        mhz = [x for x in p if x.endswith("MHz")]
        hexs = [x for x in p if x.lower().startswith("0x")]
        pct = [x for x in p if x.endswith("%")]
        if len(mhz) < 2 or not hexs or not pct:
            continue
        try:
            rows.append((float(mhz[0].split()[0]), float(mhz[1].split()[0]), int(hexs[0], 16), float(pct[0].split()[0])))
        except ValueError:
            continue
    return rows


def verdict(path):
    rows = parse(path)
    busy = [r for r in rows if r[3] > MIN_UTIL]
    out = {"file": str(path), "n": len(rows), "n_busy": len(busy), "n_util_ge_50": sum(1 for r in rows if r[3] >= HI_UTIL)}
    if len(busy) < MIN_BUSY:
        out["verdict"] = "INSUFFICIENT"
        out["reason"] = f"{len(busy)} busy samples (< {MIN_BUSY})"
        return out
    sm = [r[0] for r in busy]
    mem = [r[1] for r in busy]
    bits = {}
    for r in busy:
        for b, name in SLOW.items():
            if r[2] & b:
                bits[name] = bits.get(name, 0) + 1
    out.update(sm_min=min(sm), sm_max=max(sm), mem_min=min(mem), mem_max=max(mem),
               slowdown_samples={k: v for k, v in bits.items()})
    why = []
    if min(sm) != max(sm):
        why.append(f"SM clock not constant ({min(sm):g}-{max(sm):g} MHz)")
    if min(mem) != max(mem):
        why.append(f"memory clock not constant ({min(mem):g}-{max(mem):g} MHz)")
    if bits:
        why.append("slowdown bits: " + ", ".join(f"{k} {v}/{len(busy)}" for k, v in sorted(bits.items())))
    out["verdict"] = "INVALID" if why else "VALID"
    out["reason"] = "; ".join(why) if why else f"SM {min(sm):g} MHz constant, mem {min(mem):g} MHz constant, no slowdown bits"
    return out


def files(args):
    for a in args:
        p = Path(a)
        if p.is_dir():
            for f in sorted(p.rglob("*.csv")):
                if parse(f):
                    yield f
        else:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = [verdict(f) for f in files(a.paths)]
    for r in res:
        rng = f"sm {r.get('sm_min', '-')}..{r.get('sm_max', '-')} mem {r.get('mem_min', '-')}..{r.get('mem_max', '-')}"
        print(f"{r['verdict']:12s} busy {r['n_busy']:5d}/{r['n']:5d}  {rng}  {r['reason']}  [{r['file']}]")
    if a.json:
        Path(a.json).write_text(json.dumps({"rule": "P4 validity, pre-registered 2026-10-31 (KernelLab 31h)", "min_util": MIN_UTIL,
                                            "min_busy": MIN_BUSY, "logs": res}, indent=1))
    # KernelLab 31i: nonzero exit when any log is INVALID (1) or only INSUFFICIENT (2); the logs have no header (nvidia-smi
    # noheader), so columns are matched per line by unit (MHz / 0x / %), which `parse` already enforces
    sys.exit(1 if any(r['verdict'] == 'INVALID' for r in res) else 2 if any(r['verdict'] == 'INSUFFICIENT' for r in res) else 0)


if __name__ == "__main__":
    main()
