#!/usr/bin/env python3
"""All-kernel phase report: ncu source export + schedule + clean per-kernel times -> phase tables.

  python3 phase_report.py --dir DIR --tag T --problem P [--times kernels_n.csv] [--gaps gaps_n.csv] [--shapes-csv shapes_n.csv]
                          [--sass DIR/ncu_T.sass.csv] [--raw DIR/ncu_T.raw.csv]

DIR/ncu_T.schedule.json (ftdrv.py --mode ncu) lists the shapes in order; the ncu result list is cut into shapes at the
`spin_kernel` marker result that ftdrv launches before each replay. Kernel clean time = the same kernel's median
in-graph duration from the P2 node trace (--times, ordinal-aligned to the ncu results with memset / memcpy nodes
skipped and the kernel names compared). phase_us = sample share x that clean time, labelled "ncu-proportion x clean
time". ncu's own duration is printed once per kernel as ncu_dur_us_NOT_TIMING and never enters a time column.

Writes phase_<P>_<T>.csv (long: one row per kernel x phase and per kernel x stall reason), phase_<P>_<T>.md (one table per
shape: kernels in launch order with their phase microseconds, gaps between them), kernel_stats_<P>_<T>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))      # h200/ for ncu_summary
import ftlib  # noqa: E402
import phase_attr as pa  # noqa: E402

STAT_COLS = {
    "gpu__time_duration.sum": "ncu_dur_us_NOT_TIMING", "launch__grid_size": "grid", "launch__block_size": "block",
    "launch__registers_per_thread": "regs", "launch__shared_mem_per_block_dynamic": "dyn_smem_b",
    "launch__shared_mem_per_block_static": "static_smem_b", "launch__occupancy_limit_registers": "occ_lim_regs",
    "launch__occupancy_limit_shared_mem": "occ_lim_smem", "sm__warps_active.avg.pct_of_peak_sustained_active": "achieved_occ_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_sol_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "mem_sol_pct",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": "dram_sol_pct",
    "sm__inst_executed_pipe_tensor_op_hmma.avg.pct_of_peak_sustained_active": "hmma_pipe_pct",
}


LOW_SAMPLES = 300      # fewer warp-stall samples than this: the phase shares of that kernel are noisy (flagged "LOW")


def norm(n: str) -> str:
    n = re.sub(r"\(.*$", "", n.strip())
    n = re.sub(r"^void\s+", "", n)
    return re.sub(r"\s+", "", n).lower()[:40]


def is_spin(name: str) -> bool:
    return "spin_kernel" in name


def split_shapes(blocks: list[dict], schedule: dict) -> list[tuple[dict, list[dict]]]:
    """Blocks -> [(schedule entry, kernel blocks)] cut at the spin markers (one marker precedes each shape's replay)."""
    groups, cur = [], None
    for b in blocks:
        if is_spin(b["name"]):
            cur = []
            groups.append(cur)
        elif cur is not None:
            cur.append(b)
    return list(zip(schedule["shapes"], groups))


def align_times(blocks: list[dict], kern_rows: list[dict]) -> tuple[list[float | None], str]:
    """Clean us per ncu block from the nsys kernel rows of the same shape. Skips '[CUDA ...]' nodes in the nsys list."""
    ks = [k for k in kern_rows if not k["kernel"].startswith("[CUDA")]
    ks.sort(key=lambda k: int(k["ordinal"]))
    if not ks:
        return [None] * len(blocks), "none"
    out, how = [None] * len(blocks), "name"
    j = 0
    for i, b in enumerate(blocks):
        nb = norm(b["name"])
        # greedy: next nsys kernel with the same normalised name prefix
        hit = next((t for t in range(j, len(ks)) if norm(ks[t]["kernel"]) == nb), None)
        if hit is None:
            if len(ks) == len(blocks):
                hit, how = i, "ordinal"
            else:
                continue
        out[i] = float(ks[hit]["dur_us"])
        j = hit + 1
    if all(v is None for v in out):
        how = "none"
    return out, how


def read_raw_stats(raw_csv: Path) -> list[dict]:
    try:
        from ncu_summary import read_ncu_raw
    except Exception:  # noqa: BLE001
        return []
    rows = read_ncu_raw(raw_csv) if raw_csv and raw_csv.exists() else []
    out = []
    for r in rows:
        d = {"name": r.get("Kernel Name", "")}
        for k, v in STAT_COLS.items():
            if k in r:
                d[v] = ftlib.to_float(str(r[k]).replace(",", ""))
        if "ncu_dur_us_NOT_TIMING" in d:
            d["ncu_dur_us_NOT_TIMING"] /= 1e3    # raw base units: ns
        out.append(d)
    return out


def build(dir_: Path, tag: str, problem: str, times: Path | None, gaps: Path | None, shapes_csv: Path | None,
          sass: Path | None = None, raw: Path | None = None):
    sched = json.loads((dir_ / f"ncu_{tag}.schedule.json").read_text())
    blocks = pa.read_blocks(sass or (dir_ / f"ncu_{tag}.sass.csv"))      # .csv.gz accepted
    groups = split_shapes(blocks, sched)
    krows = ftlib.read_rows(times) if times and times.exists() else []
    grows = ftlib.read_rows(gaps) if gaps and gaps.exists() else []
    srows = {int(r["shape_idx"]): r for r in ftlib.read_rows(shapes_csv)} if shapes_csv and shapes_csv.exists() else {}
    stats_all = read_raw_stats(raw or (dir_ / f"ncu_{tag}.raw.csv"))
    # raw results include the spin markers too, in the same order as the source blocks
    stats_by_block = {}
    if stats_all and len(stats_all) == len(blocks):
        stats_by_block = {id(b): s for b, s in zip(blocks, stats_all)}
    long_rows, stat_rows, md = [], [], []
    agg = []
    for ent, kb in groups:
        idx = ent["index"]
        times_us, how = align_times(kb, [k for k in krows if int(k["shape_idx"]) == idx])
        md.append(f"### {problem} shape {idx}: {ent['label']}  (weight {ent.get('weight')}, TASK floor {ftlib.fnum(ent.get('task_floor_us'), 1)} us)")
        sr = srows.get(idx)
        if sr:
            md.append(f"nsys span {float(sr['span_us']):.2f} us over {sr['n']} replays; clean kernel times from the node trace (alignment: {how})")
        hdr = ["#", "kernel", "clean us"] + pa.PHASES + ["samples", "mma loops", "wait loops"]
        md.append("| " + " | ".join(hdr) + " |")
        md.append("|" + "---|" * len(hdr))
        gap_by_before = {}
        for g in grows:
            if int(g["shape_idx"]) == idx:
                gap_by_before.setdefault(int(g["before_ordinal"]), []).append(g)
        shape_phase = {p: 0.0 for p in pa.PHASES}
        for o, (b, t_us) in enumerate(zip(kb, times_us)):
            tbl = pa.block_table(b)
            if not tbl:
                continue
            ctx = {"problem": problem, "shape": ent["label"], "ordinal": o, "kernel": pa.kernel_short(b["name"], 90)}
            for r in pa.rows_for_block(tbl, t_us, ctx):
                long_rows.append(r)
                if r["phase_us"] != "":
                    shape_phase[r["phase"]] += r["phase_us"]
            rs = {}
            for rname, v in sorted(_reasons(b).items(), key=lambda kv: -kv[1])[:8]:
                sh = v / tbl["samples"] if tbl["samples"] else 0.0
                long_rows.append({**ctx, "phase": f"reason:{rname}", "samples": round(v), "sample_share": round(sh, 5),
                                  "phase_us": "" if t_us is None else round(sh * t_us, 3), "kernel_clean_us": "" if t_us is None else round(t_us, 3),
                                  "label": "ncu-proportion x clean time (stall reason, any PC)"})
            cells = []
            for p in pa.PHASES:
                t = tbl["phases"][p]
                sh = t["samples"] / tbl["samples"] if tbl["samples"] else 0.0
                cells.append(f"{sh * t_us:.2f}" if t_us is not None else f"{100 * sh:.0f}%")
            md.append("| " + " | ".join([str(o), pa.kernel_short(b["name"], 48), "" if t_us is None else f"{t_us:.2f}"] + cells +
                                         [f"{tbl['samples']:.0f}" + (" LOW" if tbl["samples"] < LOW_SAMPLES else ""), str(tbl["info"]["n_mma_loops"]), str(tbl["info"]["n_wait_loops"])]) + " |")
            st = stats_by_block.get(id(b))
            if st:
                stat_rows.append({"problem": problem, "shape": ent["label"], "ordinal": o, **{k: v for k, v in st.items() if k != "name"},
                                  "kernel": ctx["kernel"]})
            for g in gap_by_before.get(o, []):
                md.append(f"| | *gap -> [{g['after_ordinal']}]* | {float(g['gap_us']):.2f} |" + " |" * (len(hdr) - 3))
        md.append("")
        tot = sum(shape_phase.values())
        md.append("shape totals (sum over kernels of phase us, ncu-proportion x clean time): " +
                  ", ".join(f"{p} {v:.2f}" for p, v in shape_phase.items() if v) + f"  [sum {tot:.2f} us]")
        md.append("")
        agg.append({"problem": problem, "shape": ent["label"], "weight": ent.get("weight"), **{p: round(v, 3) for p, v in shape_phase.items()},
                    "sum_us": round(tot, 3)})
    return long_rows, stat_rows, md, agg


def _reasons(block: dict):
    from collections import Counter
    sc = pa.stall_cols(block["hdr"])
    c = Counter()
    for _, _, col in block["rows"]:
        for s in sc:
            c[s[len(pa.STALL_PREFIX):]] += pa.num(col.get(s))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", default="p")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--times")
    ap.add_argument("--gaps")
    ap.add_argument("--shapes-csv")
    ap.add_argument("--sass")
    ap.add_argument("--raw")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    out = Path(a.out) if a.out else d
    long_rows, stat_rows, md, agg = build(d, a.tag, a.problem, Path(a.times) if a.times else None, Path(a.gaps) if a.gaps else None,
                                          Path(a.shapes_csv) if a.shapes_csv else None, Path(a.sass) if a.sass else None,
                                          Path(a.raw) if a.raw else None)
    if not long_rows:
        print("PHASE_REPORT FAILED: no kernel blocks (empty source export or no spin markers)")
        return 1
    with open(out / f"phase_{a.problem}_{a.tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pa.ROW_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(long_rows)
    (out / f"phase_{a.problem}_{a.tag}.md").write_text("\n".join(md) + "\n")
    if stat_rows:
        keys = sorted({k for r in stat_rows for k in r})
        with open(out / f"kernel_stats_{a.problem}_{a.tag}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(stat_rows)
    with open(out / f"phase_agg_{a.problem}_{a.tag}.csv", "w", newline="") as fh:
        keys = ["problem", "shape", "weight"] + pa.PHASES + ["sum_us"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(agg)
    print(f"PHASE_REPORT OK: {len(agg)} shapes, {len({(r['shape'], r['ordinal']) for r in long_rows})} kernels -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
