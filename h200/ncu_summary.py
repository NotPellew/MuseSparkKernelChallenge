#!/usr/bin/env python3
"""Compact summaries of profiler exports.

  python h200/ncu_summary.py NAME.fast.csv [--sass NAME.sass.csv] [--elf NAME.sass_sizes.csv] [--out summary.csv]
      ncu `--csv --page raw --print-units base` export -> one row per kernel result: duration, DRAM bytes and
      throughput, SM throughput, achieved occupancy, registers, grid/block, top-3 warp stalls (cycles per issued
      instruction), the no_instruction stall (instruction-cache misses), SASS size (exact from the full set's SASS
      listing; else the largest compiled variant of that kernel name in the caches = an upper bound).
  python h200/ncu_summary.py --nsys-trace NAME_cuda_gpu_trace.csv
      nsys GPU trace -> per replay: span, kernel time, idle gaps, kernel count (replays separated by the flush).
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

STALL_RX = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")


def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def read_ncu_raw(path: Path) -> list[dict]:
    rows = list(csv.reader(path.read_text(errors="replace").splitlines()))
    # ncu prints ==PROF== lines before the CSV in some versions: find the header
    start = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if start is None:
        return []
    head = rows[start]
    body = rows[start + 1:]
    if body and body[0] and body[0][0] == "":  # units row
        body = body[1:]
    return [dict(zip(head, r)) for r in body if r and r[0] != ""]


def sass_from_source_csv(path: Path) -> dict[str, int]:
    """Bytes of SASS per kernel from `ncu --page source --print-source sass --csv` (16 B per instruction)."""
    if not path or not path.exists():
        return {}
    out, cur = {}, None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r'^"?Kernel Name"?\s*[:,]\s*"?(.+?)"?\s*$', line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, 0)
            continue
        if cur and re.match(r'^"?(0x)?[0-9a-fA-F]{4,}"?,', line):
            out[cur] += 16
    return out


def read_elf_csv(path: Path) -> dict[str, int]:
    if not path or not path.exists():
        return {}
    out: dict[str, int] = {}
    with open(path) as fh:  # several compiled variants of one kernel name (autotune / other files): keep the largest
        for r in csv.DictReader(fh):
            out[r["kernel"]] = max(out.get(r["kernel"], 0), int(r["bytes"]))
    return out


def summarize(raw: Path, sass: Path | None, elf: Path | None, out: Path | None):
    rows = read_ncu_raw(raw)
    if not rows:
        print(f"no kernel rows in {raw}")
        return 1
    sizes = sass_from_source_csv(sass) if sass else {}
    elf_sizes = read_elf_csv(elf) if elf else {}
    res = []
    for r in rows:
        name = r.get("Kernel Name", "?")
        stalls = {}
        for k, v in r.items():
            m = STALL_RX.fullmatch(k)
            if m and _f(v) is not None:
                stalls[m.group(1)] = _f(v)
        top = sorted(stalls.items(), key=lambda kv: -kv[1])[:3]
        size = sizes.get(name)
        if size is None:
            size = next((b for k, b in elf_sizes.items() if k == name or k in name or name in k), None)
        dur = _f(r.get("gpu__time_duration.sum"))
        rd = _f(r.get("dram__bytes_read.sum"))
        res.append({
            "id": r.get("ID"), "kernel": name, "grid": r.get("Grid Size") or r.get("launch__grid_size"),
            "block": r.get("Block Size") or r.get("launch__block_size"),
            "regs": r.get("launch__registers_per_thread"),
            "dur_us": round(dur / 1e3, 3) if dur else None,
            "dram_read_mb": round(rd / 2 ** 20, 2) if rd is not None else None,
            "dram_write_mb": round(_f(r.get("dram__bytes_write.sum")) / 2 ** 20, 2) if _f(r.get("dram__bytes_write.sum")) is not None else None,
            "dram_tbps": round(rd / dur / 1e3, 2) if rd and dur else None,
            "dram_pct": _f(r.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")),
            "sm_pct": _f(r.get("sm__throughput.avg.pct_of_peak_sustained_elapsed")),
            "occ_pct": _f(r.get("sm__warps_active.avg.pct_of_peak_sustained_active")),
            "l2_hit_pct": _f(r.get("lts__t_sector_hit_rate.pct")),
            # GH100: the hmma pipe metric includes HGMMA (wgmma); _tensor_ covers every tensor op
            "tensor_pct": _f(r.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"))
            if r.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active") not in (None, "")
            else _f(r.get("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active")),
            "gmma_inst": _f(r.get("sm__inst_executed_pipe_tensor_op_gmma.sum")),
            "stall_no_instruction": stalls.get("no_instruction"),
            "top_stalls": " ".join(f"{k}:{v:.2f}" for k, v in top),
            "sass_kb": round(size / 1024, 1) if size else None,
        })
    if out:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
            w.writeheader()
            w.writerows(res)
    print(f"{'kernel':<44} {'us':>7} {'rdMB':>7} {'TB/s':>5} {'dram%':>5} {'sm%':>5} {'occ%':>5} {'regs':>4} "
          f"{'sassKB':>6} {'noinst':>6}  top stalls")
    for x in res[:60]:
        print(f"{x['kernel'][:44]:<44} {x['dur_us'] or 0:7.2f} {x['dram_read_mb'] or 0:7.2f} {x['dram_tbps'] or 0:5.2f} "
              f"{x['dram_pct'] or 0:5.1f} {x['sm_pct'] or 0:5.1f} {x['occ_pct'] or 0:5.1f} {x['regs'] or '-':>4} "
              f"{x['sass_kb'] or 0:6.1f} {x['stall_no_instruction'] or 0:6.2f}  {x['top_stalls']}")
    # METRIC lines for run_all (first iteration's kernels)
    tot = sum(x["dur_us"] or 0 for x in res)
    print(f"METRIC ncu_kernels={len(res)}")
    print(f"METRIC ncu_total_us={tot:.2f}")
    return 0


def nsys_trace(path: Path):
    if not path.exists():
        print(f"no {path}")
        return 1
    rows = list(csv.DictReader(path.read_text(errors="replace").splitlines()))
    if not rows:
        return 1
    sk = next(k for k in rows[0] if k.startswith("Start"))
    dk = next(k for k in rows[0] if k.startswith("Duration"))
    nk = "Name" if "Name" in rows[0] else list(rows[0])[-1]
    groups, cur = [], []
    for r in sorted(rows, key=lambda r: _f(r[sk]) or 0):
        n = r.get(nk, "")
        if "_replica_flush" in n:
            if cur:
                groups.append(cur)
            cur = []
            continue
        if _f(r[dk]) is None or "memcpy" in n.lower() or "memset" in n.lower() and not cur:
            continue
        cur.append((_f(r[sk]), _f(r[dk]), n))
    if cur:
        groups.append(cur)
    spans = []
    for i, g in enumerate(groups):
        s0 = min(a for a, _, _ in g)
        s1 = max(a + d for a, d, _ in g)
        busy = sum(d for _, d, _ in g)
        spans.append((s1 - s0) / 1e3)
        print(f"replay {i}: span {(s1 - s0) / 1e3:8.2f} us  kernel time {busy / 1e3:8.2f} us  "
              f"idle {(s1 - s0 - busy) / 1e3:7.2f} us  kernels {len(g)}")
    if spans:
        print(f"METRIC nsys_span_us={statistics.median(spans):.2f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?")
    ap.add_argument("--sass", default=None)
    ap.add_argument("--elf", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nsys-trace", default=None)
    a = ap.parse_args()
    if a.nsys_trace:
        return nsys_trace(Path(a.nsys_trace))
    return summarize(Path(a.raw), Path(a.sass) if a.sass else None, Path(a.elf) if a.elf else None,
                     Path(a.out) if a.out else None)


if __name__ == "__main__":
    sys.exit(main())
