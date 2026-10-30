"""nvidia-smi clock sample reader (P4): CSV lines `timestamp, <sm> MHz, <mem> MHz, 0x<reasons>, <util> %`
(h200/results/c7_ncu_clock/clk_*.csv).  Busy-only = samples with util > 0, or util >= `min_util` when given (FT-2 / ft_phase: 50, `ftlib.smi_summary`).  A sixth `power.draw` column, as the FT logs have, is ignored.  clocks_event_reasons bits: 0x1 GPU idle,
0x2 applications clocks setting, 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal."""
import statistics
from pathlib import Path


def read(path, min_util=None):
    rows = []
    for line in Path(path).read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5 or not p[1].endswith("MHz"):
            continue
        try:
            rows.append((float(p[1].split()[0]), int(p[3], 16), float(p[4].split()[0])))
        except ValueError:
            continue
    busy = [r for r in rows if (r[2] >= min_util if min_util else r[2] > 0)]
    out = {"n": len(rows), "n_busy": len(busy), "file": path}
    if busy:
        out["busy_sm_mhz_median"] = statistics.median(r[0] for r in busy)
        out["busy_sm_mhz_min"] = min(r[0] for r in busy)
        out["sw_power_cap_frac"] = sum(1 for r in busy if r[1] & 0x4) / len(busy)
        out["any_slowdown_frac"] = sum(1 for r in busy if r[1] & ~0x1) / len(busy)
    return out
