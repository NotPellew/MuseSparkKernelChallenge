"""FT-1 Nsight Compute readers (CPU): `ncu -i rep --csv --page raw --print-units base` -> per-result metric dicts, mapped
to (segment, kernel) via the driver's marker kernels, plus a short MECHANISM line per kernel.

Labels (pre-registered): node-mode rows are "standalone (node replay)": each kernel node replayed alone, cold L2
(--cache-control all), no PDL overlap, plus ncu's fixed per-kernel overhead, so their durations are NOT timing (C7: node
sum +19 % over a clean replay). Graph-mode rows are whole-graph in-context counters; their duration is NOT timing either
(C7: 218-450 us vs 69.9 us). A mechanism line says what the counters show, never why the time is lost ("mechanism, not
cause") until a counterfactual arm confirms it.
"""
from __future__ import annotations

import csv
import re

KEY = {   # short name -> raw metric (first one present wins)
    "dur_us": ["gpu__time_duration.sum"],
    "sm_hz": ["sm__cycles_elapsed.avg.per_second"],
    "dram_rd_B": ["dram__bytes_read.sum"],
    "dram_wr_B": ["dram__bytes_write.sum"],
    "dram_pct": ["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "mem_pct": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l2_hit": ["lts__t_sector_hit_rate.pct"],
    "occ_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "issue_pct": ["sm__inst_issued.avg.pct_of_peak_sustained_active", "smsp__issue_active.avg.pct_of_peak_sustained_active"],
    "tensor_pct": ["sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                   "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active"],
    "regs": ["launch__registers_per_thread"],
    "grid": ["launch__grid_size"],
    "block": ["launch__block_size"],
    "smem_B": ["launch__shared_mem_per_block_dynamic"],
    "waves": ["launch__waves_per_multiprocessor"],
    "sm_active_pct": ["sm__cycles_active.avg"],   # cycles; ratio to elapsed computed below
    "sm_elapsed": ["sm__cycles_elapsed.avg"],
}
STALL = re.compile(r"^smsp__average_warps?_(?:latency_)?issue_stalled_(\w+?)(?:_per_issue_active)?\.ratio$"
                   r"|^smsp__pcsamp_warps_issue_stalled_(\w+)$")


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def read_raw(path) -> list[dict]:
    """rows of the raw page; the first data row is the units row (--print-units base) and is skipped"""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return []
    h = rows[0]
    out = []
    for r in rows[1:]:
        if len(r) != len(h) or r[0] == "":   # units row (empty ID) / ragged rows
            continue
        out.append(dict(zip(h, r)))
    return out


def metrics(row: dict) -> dict:
    m = {"name": row.get("Kernel Name", ""), "id": row.get("ID", ""), "grid_size": row.get("Grid Size", "")}
    for k, cands in KEY.items():
        for c in cands:
            if c in row and num(row[c]) is not None:
                m[k] = num(row[c])
                break
    if "dur_us" in m:
        m["dur_us"] /= 1e3
    if m.get("sm_elapsed"):
        m["sm_active_frac"] = (m.get("sm_active_pct") or 0) / m["sm_elapsed"]
    m.pop("sm_active_pct", None)
    stalls = {}
    for c, v in row.items():
        g = STALL.match(c)
        if g and num(v) is not None and "not_issued" not in c and not c.endswith(("_selected", "_selected_per_issue_active.ratio")):
            stalls[g.group(1) or g.group(2)] = num(v)
    if stalls:
        tot = sum(stalls.values()) or 1.0
        m["stalls_top"] = sorted(((k, v / tot) for k, v in stalls.items()), key=lambda x: -x[1])[:3]
    if m.get("dur_us") and m.get("dram_rd_B") is not None:
        m["dram_TBps"] = ((m.get("dram_rd_B") or 0) + (m.get("dram_wr_B") or 0)) / (m["dur_us"] * 1e-6) / 1e12
    return m


def grid_x(row: dict):
    g = re.match(r"\(?\s*(\d+)", row.get("Grid Size", "") or "")
    return int(g.group(1)) if g else None


def map_to_segments(rows: list[dict], plan: dict) -> list[tuple[int, int, dict]]:
    """[(seg, replay-local kernel index, metrics)] using the _ft1_marker results as segment starts (ncu per-range mode)"""
    begin = {p["begin"]: p["seg"] for p in plan.get("segments", [])}
    end = {p["end"]: p["seg"] for p in plan.get("segments", [])}
    out, seg, k = [], None, 0
    for r in rows:
        if "_ft1_marker" in r.get("Kernel Name", ""):
            gx = grid_x(r)
            seg = begin.get(gx) if gx in begin else (None if gx in end else seg)
            k = 0
            continue
        if seg is not None:
            out.append((seg, k, metrics(r)))
            k += 1
    return out


def mechanism(m: dict, peak_TBps: float = 4.8) -> str:
    """one line of what the counters show (NOT the cause)"""
    p = []
    if m.get("dram_TBps") is not None:
        p.append(f"DRAM {m['dram_TBps']:.2f} TB/s ({100 * m['dram_TBps'] / peak_TBps:.0f} % of 4.8)")
    for k, lab in (("sm_pct", "SM thr"), ("mem_pct", "mem thr"), ("occ_pct", "occ"), ("issue_pct", "issue"),
                   ("tensor_pct", "tensor"), ("l2_hit", "L2 hit")):
        if m.get(k) is not None:
            p.append(f"{lab} {m[k]:.0f}%")
    if m.get("sm_active_frac") is not None:
        p.append(f"SM active {100 * m['sm_active_frac']:.0f}% of elapsed")
    if m.get("stalls_top"):
        p.append("stalls " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in m["stalls_top"]))
    if m.get("grid") is not None:
        p.append(f"grid {m['grid']:.0f} x {m.get('block', 0):.0f}, regs {m.get('regs', 0):.0f}")
    return "; ".join(p) + " [ncu standalone node replay; mechanism, not cause]"
