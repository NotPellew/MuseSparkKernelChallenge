#!/usr/bin/env python3
"""Fold the roof sweep (graph-replay timing + ncu fast set) into the report's tables.

  python h200/dev_roof/roof_table.py --which moe --time h200/results/dev_roof/time/moe_a.json \
         --ncu h200/results/dev_roof/ncu [--md OUT.md] [--json OUT.json]

Numbers per scored shape and per kernel:
  t        judge-like graph-replay time, net of the measured replay overhead (roof_time.py)
  bytes    DRAM read+write over the replay (ncu fast set, cold L2 per kernel; graph totals cross-checked)
  TB/s     bytes/t, against the 4.3 TB/s LDG/TMA ceiling the challenge's own probes measure
  flops    from the input (routes / attended tokens), against 989 TFLOP/s bf16 dense peak
  floor    max(bytes/4.3 TB/s, flops/989 TFLOP/s, 0.66 us), lost = t - floor
  tensor   sm__pipe_tensor_cycles_active (% of peak), sm_busy = sm__throughput, occ = warps active
  waves    launch__waves_per_multiprocessor; 1 wave => every idle cycle is tail/imbalance
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

TB_S_CEIL = 4.3e12          # judge-measured LDG/TMA ceiling (Yannic's number)
TF_PEAK = 989e12            # bf16 dense peak, H200 SXM
FIXED_US = 0.66             # smallest thing the judge can time
SMS = 132

STALL_RX = re.compile(r"smsp__average_warps_issue_stalled_(\w+?)_per_issue_active\.ratio")


def _f(v):
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def read_csv(path: Path):
    rows = list(csv.reader(path.read_text(errors="replace").splitlines()))
    h = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if h is None:
        return [], []
    head = rows[h]
    body = [r for r in rows[h + 1:] if r and r[0] and r[0][0].isdigit()]
    return head, [dict(zip(head, r)) for r in body]


def kernel_rows(fast_csv: Path) -> list[dict]:
    head, body = read_csv(fast_csv)
    out = []
    for d in body:
        stalls = sorted(((m.group(1), _f(v)) for k, v in d.items() if (m := STALL_RX.match(k)) and _f(v)),
                        key=lambda kv: -(kv[1] or 0))
        out.append(dict(
            kernel=d.get("Kernel Name", "?"),
            us=(_f(d.get("gpu__time_duration.sum")) or 0) / 1e3,  # ncu raw units: ns
            rd_mb=(_f(d.get("dram__bytes_read.sum")) or 0) / 2 ** 20,
            wr_mb=(_f(d.get("dram__bytes_write.sum")) or 0) / 2 ** 20,
            dram_pct=_f(d.get("dram__throughput.avg.pct_of_peak_sustained_elapsed")),
            sm_pct=_f(d.get("sm__throughput.avg.pct_of_peak_sustained_elapsed")),
            occ_pct=_f(d.get("sm__warps_active.avg.pct_of_peak_sustained_active")),
            l2_hit=_f(d.get("lts__t_sector_hit_rate.pct")),
            tensor_pct=_f(d.get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active")),
            gmma=_f(d.get("sm__inst_executed_pipe_tensor_op_gmma.sum")),
            grid=int(_f(d.get("launch__grid_size")) or 0),
            block=int(_f(d.get("launch__block_size")) or 0),
            regs=int(_f(d.get("launch__registers_per_thread")) or 0),
            smem=int(_f(d.get("launch__shared_mem_per_block")) or 0),
            waves=_f(d.get("launch__waves_per_multiprocessor")),
            stalls=stalls[:6],
        ))
    return out


def graph_totals(graph_csv: Path):
    head, body = read_csv(graph_csv)
    if not body:
        return None
    d = body[0]
    t = (_f(d.get("gpu__time_duration.sum")) or 0) / 1e3
    rd = (_f(d.get("dram__bytes_read.sum")) or 0) / 2 ** 20
    wr = (_f(d.get("dram__bytes_write.sum")) or 0) / 2 ** 20
    return dict(us=t, rd_mb=rd, wr_mb=wr)


def med(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, choices=["moe", "attn"])
    ap.add_argument("--time", required=True)
    ap.add_argument("--ncu", required=True)
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    doc = json.loads(Path(a.time).read_text())
    ncu_dir = Path(a.ncu)
    prefix = "moe" if a.which == "moe" else "attn"
    rows = []
    for sh in doc["shapes"]:
        i = sh["index"]
        fast = ncu_dir / f"{prefix}_i{i}.fast.csv"
        graph = ncu_dir / f"{prefix}_i{i}.graph.csv"
        krs = kernel_rows(fast) if fast.exists() else []
        gt = graph_totals(graph) if graph.exists() else None
        # one entry per distinct kernel name (average over the ncu replays)
        byname: dict[str, dict] = {}
        for kr in krs:
            cur = byname.setdefault(kr["kernel"], {**kr, "n": 0, "_us": [], "_rd": [], "_wr": [], "_tp": [], "_sm": []})
            cur["n"] += 1
            for k, src in (("_us", "us"), ("_rd", "rd_mb"), ("_wr", "wr_mb"), ("_tp", "tensor_pct"), ("_sm", "sm_pct")):
                cur[k].append(kr[src])
        kernels = []
        for name, cur in byname.items():
            kernels.append(dict(kernel=name, us=med(cur["_us"]), rd_mb=med(cur["_rd"]), wr_mb=med(cur["_wr"]),
                                tensor_pct=med(cur["_tp"]), sm_pct=med(cur["_sm"]), occ_pct=cur["occ_pct"],
                                dram_pct=cur["dram_pct"], l2_hit=cur["l2_hit"], grid=cur["grid"],
                                block=cur["block"], regs=cur["regs"], smem=cur["smem"], waves=cur["waves"],
                                stalls=cur["stalls"], n=cur["n"]))
        bytes_mb = sum(k["rd_mb"] + k["wr_mb"] for k in kernels) if kernels else 0.0
        t_us = sh["median_net_us"]
        m = sh["math"]
        flops = float(m.get("flops") or 0)
        tb = bytes_mb * 2 ** 20 / (t_us * 1e-6) / 1e12
        fl_us = flops / TF_PEAK * 1e6
        bw_us = bytes_mb * 2 ** 20 / TB_S_CEIL * 1e6
        floor = max(bw_us, fl_us, FIXED_US)
        useful = float(m.get("kv_bytes") or m.get("w_bytes") or 0) / 2 ** 20  # MB, modelled minimum
        rows.append(dict(
            index=i, label=sh["label"], load=sh["load"], weight=sh["weight"], floor_task_us=sh["floor_us"],
            t_us=t_us, raw_us=sh["median_raw_us"], p10_us=sh["p10_raw_us"], best_us=sh["best_raw_us"],
            bytes_mb=bytes_mb, tb_s=tb, flops=flops, flops_us=fl_us, bw_us=bw_us,
            floor_us=floor, lost_us=t_us - floor, useful_mb=useful,
            overread=(bytes_mb / useful) if useful else None,
            tensor_pct=med([k["tensor_pct"] for k in kernels]),
            sm_pct=med([k["sm_pct"] for k in kernels]),
            idle_us=t_us * (1 - (med([k["sm_pct"] for k in kernels]) or 0) / 100.0),
            waves=med([k["waves"] for k in kernels]), grid=med([k["grid"] for k in kernels]),
            kernels=kernels, graph_totals=gt, math=m))
    # score sensitivity: a shape's share of its load's weighted time (the score's per-load ratio)
    loads: dict[str, float] = {}
    for r in rows:
        loads[r["load"]] = loads.get(r["load"], 0.0) + r["weight"] * r["t_us"]
    for r in rows:
        r["load_t_us"] = loads[r["load"]]
        r["load_share_pct"] = 100.0 * r["weight"] * r["lost_us"] / loads[r["load"]] if loads[r["load"]] else 0.0
    # linear fit t = a + bytes/R over the scored shapes (fixed cost + stream rate), least squares
    fit = None
    pts = [(r["bytes_mb"], r["t_us"]) for r in rows if r["bytes_mb"]]
    if len(pts) >= 3:
        n = len(pts)
        sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts); sxy = sum(p[0] * p[1] for p in pts)
        den = n * sxx - sx * sx
        slope = (n * sxy - sx * sy) / den if den else 0.0
        icpt = (sy - slope * sx) / n
        resid = max(abs(p[1] - (icpt + slope * p[0])) for p in pts)
        fit = dict(fixed_us=icpt, us_per_mb=slope, tb_s=(1.0 / slope) if slope else None, max_resid_us=resid)
    rows.sort(key=lambda r: -(r["lost_us"] * r["weight"]))

    out = dict(file=doc["file"], problem=doc["problem"], overhead_us=doc["overhead_us"], fit=fit, rows=rows)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))

    L = []
    L.append(f"### {doc['problem']} — per-shape roofline (`{Path(doc['file']).name}`, "
             f"replay overhead {doc['overhead_us']:.2f} µs subtracted)\n")
    L.append("| # | shape | w | t µs | DRAM MB | TB/s | of 4.3 | flops-us | floor µs | **lost µs** | "
             "lost×w | % of its load | tensor % | SM busy % | waves | grid |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['index']} | {r['label']} | {r['weight']} | {r['t_us']:.2f} | {r['bytes_mb']:.1f} | "
                 f"{r['tb_s']:.2f} | {100 * r['tb_s'] / 4.3:.0f}% | {r['flops_us']:.1f} | {r['floor_us']:.2f} | "
                 f"**{r['lost_us']:.2f}** | {r['lost_us'] * r['weight']:.0f} | {r['load_share_pct']:.1f}% | "
                 f"{r['tensor_pct'] or 0:.1f} | {r['sm_pct'] or 0:.0f} | {r['waves'] or 0:.2f} | {r['grid'] or 0:.0f} |")
    L.append("")
    L.append("| # | shape | modelled min MB | measured MB | over-read | idle µs (t·(1−SM busy)) | top stalls |")
    L.append("|---:|---|---:|---:|---:|---:|---|")
    for r in rows:
        st = rows and r["kernels"][0]["stalls"] if r["kernels"] else []
        stxt = " ".join(f"{k}:{v:.2f}" for k, v in st)
        ov = f"{r['overread']:.2f}×" if r["overread"] else "-"
        L.append(f"| {r['index']} | {r['label']} | {r['useful_mb']:.1f} | {r['bytes_mb']:.1f} | {ov} | "
                 f"{r['idle_us']:.2f} | {stxt} |")
    L.append("")
    L.append("Per kernel (ncu fast set, cold L2 per kernel):\n")
    L.append("| # | kernel | grid×block | regs | smem KB | µs | rd MB | wr MB | DRAM % | tensor % | SM % | occ % | L2 hit % |")
    L.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        for k in r["kernels"]:
            L.append(f"| {r['index']} | `{k['kernel']}` | {k['grid']}×{k['block']} | {k['regs']} | "
                     f"{k['smem'] / 1024:.0f} | {k['us']:.2f} | {k['rd_mb']:.1f} | {k['wr_mb']:.2f} | "
                     f"{k['dram_pct'] or 0:.0f} | {k['tensor_pct'] or 0:.1f} | {k['sm_pct'] or 0:.0f} | "
                     f"{k['occ_pct'] or 0:.1f} | {k['l2_hit'] or 0:.0f} |")
    L.append("")
    L.append("| load | Σ w·t µs | Σ w·lost µs | lost share of the load | score gain if the whole gap closed |")
    L.append("|---|---:|---:|---:|---:|")
    for name, tot in sorted(loads.items()):
        lost = sum(r["weight"] * r["lost_us"] for r in rows if r["load"] == name)
        share = lost / tot if tot else 0.0
        L.append(f"| {name} | {tot:.1f} | {lost:.1f} | {100 * share:.1f}% | "
                 f"{100 * ((1 / (1 - share)) ** (1 / max(1, len(loads))) - 1):.1f}% |")
    if fit:
        L.append(f"fit over the scored shapes: `t = {fit['fixed_us']:.2f} us + bytes / {fit['tb_s']:.2f} TB/s` "
                 f"(max residual {fit['max_resid_us']:.1f} us)")
    txt = "\n".join(L)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()
