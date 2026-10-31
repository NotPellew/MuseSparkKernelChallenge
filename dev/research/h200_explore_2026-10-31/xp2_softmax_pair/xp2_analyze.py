#!/usr/bin/env python3
"""XP2 analysis + verdict. The rule is fixed in XP2_PREREG.md (sealed by md5 before any run); thresholds live in ONE place below.

  python3 xp2_analyze.py RESULTS_DIR   -> RESULTS_DIR/{xp2_cells.csv, xp2_report.md, xp2_pipes.svg, verdict.json}; last stdout line
                                          `XP2 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID.
CPU only. Reads raw_B1.json raw_B2.json (clean unprofiled CUDA-graph timing), static_gate_*.json (SASS + static resources),
numerics_*.json, p4_B*.json (clock validity), optional nsys_kernels.json (separate profiled pass). Raw samples are never modified.

Labels used in the report: MEASURED (a number read from a raw file), STATIC (read from SASS / ptxas, not a time), CLAIMED (analytic
formula from the kernel structure), INFERRED (a reason or a pipe budget no instrument measured).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp2_util as xu  # noqa: E402

NS = (1, 2, 4, 8)
SHAPES = {"short": {"nt": 2, "reps": 256}, "long": {"nt": 1024, "reps": 1}}
AA_TOL = 0.015            # |median(twin/control) - 1| must be <= this in every (block, cell, grouping), else INVALID
BAND = 0.02               # attention noise band (RUN_TEMPLATE): GAIN needs CI low > 1+BAND, LOSS needs CI high < 1-BAND
MUFU_PER_CLK_SM = 16      # CLAIMED: 4 SFU lanes x 4 sub-partitions per SM on Hopper (ex2.approx = 1 MUFU op per lane)
HMMA_PER_CLK_SM = 1.0     # CLAIMED: m16n8k16 bf16 = 2048 FMA; dense peak 4096 FLOP/clk/SM (989 TFLOPS / 132 SM / 1.83 GHz) => 1 per clk at peak
CLK_MAX_HZ = 1.98e9       # conservative upper clock for floors when no P4 clock is available (lower floor = fewer false INVALIDs)
ISSUE_PER_CLK_SM = 4      # warp-instructions per clock per SM (4 sub-partitions x 1)


def name(nb, g, twin=False):
    return f"NB{nb}_G{g}" + ("_twin" if twin else "")


def floors(nb, g, warps_per_sm, clk_hz):
    """per 'round' = one PAIR for every resident warp of one SM. CLAIMED op counts from the kernel structure:
    ex2 per warp per pair = 32*NB (p) + alpha (G1: 2*NB, G2: NB); mma = 2 tiles x 16 per nb = 32*NB."""
    ex2 = warps_per_sm * 32 * (32 * nb + (2 if g == 1 else 1) * nb)           # lane-ops
    mma = warps_per_sm * 32 * nb
    return {"mufu_us": ex2 / MUFU_PER_CLK_SM / clk_hz * 1e6, "tensor_us": mma / HMMA_PER_CLK_SM / clk_hz * 1e6}


def pairs_per_warp(shape):
    return SHAPES[shape]["reps"] * (SHAPES[shape]["nt"] // 2)


def load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def analyze(res: Path):
    invalid = []
    blocks = {b: load_json(res / f"raw_B{b}.json") for b in (1, 2)}
    for b, d in blocks.items():
        if d is None:
            invalid.append(f"raw_B{b}.json missing")
    # --- gate files written by the driver (each process wrote its own)
    gates = {}
    for g in ("static_gate_warm.json", "static_gate_measure1.json", "static_gate_measure2.json", "static_gate_static_minb1.json"):
        d = load_json(res / g)
        if d is None:
            invalid.append(f"{g} missing")
            continue
        gates[g] = d
        if d["static"]["errors"]:
            invalid.append(f"{g}: static errors {d['static']['errors'][:2]}")
        if not d["sass"]["pass"]:
            invalid.append(f"{g}: SASS gate fatal {d['sass']['fatal'][:2]}")
    for n in ("numerics_warm.json", "numerics_measure1.json", "numerics_measure2.json"):
        d = load_json(res / n)
        if d is None:
            invalid.append(f"{n} missing")
        elif d["errors"] or not d["rows"]:
            invalid.append(f"{n}: errors {d['errors'][:2]}")
    for b, d in blocks.items():
        if d is not None and d["graph_numeric_errors"]:
            invalid.append(f"B{b} graph numerics: {d['graph_numeric_errors'][:2]}")
    md5s = {d["so_md5"] for d in blocks.values() if d} | {gates[g]["so_md5"] for g in gates if "minb1" not in g}
    if len(md5s) > 1:
        invalid.append(f"timed .so differs between processes: {sorted(md5s)}")
    # --- P4 clock validity per timing block
    clk = None
    for b in (1, 2):
        p = load_json(res / f"p4_B{b}.json")
        if p is None:
            invalid.append(f"p4_B{b}.json missing")
            continue
        v = [l["verdict"] for l in p["logs"]]
        if v != ["VALID"]:
            invalid.append(f"P4 B{b}: {v} ({[l.get('reason') for l in p['logs']]})")
        else:
            clk = p["logs"][0].get("sm_max")
    clk_hz = clk * 1e6 if clk else CLK_MAX_HZ
    # --- static isolation per NB (SASS equality of loads/MMA/stores, equal occupancy and dynamic smem)
    iso, iso_why = {}, {}
    ref_gate = gates.get("static_gate_measure1.json") or next(iter(gates.values()), None)
    for nb in NS:
        why = []
        if ref_gate:
            s = ref_gate["sass"]["configs"].get(str(nb), {})
            c = ref_gate["static"]["configs"].get(str(nb), {})
            why += s.get("reasons", []) + c.get("reasons", [])
        iso[nb] = not why and ref_gate is not None
        iso_why[nb] = why
    cells, aa, floor_viol = [], [], []
    if all(blocks.values()):
        arms = {a["name"]: a for a in blocks[1]["arms"]}
        for b, d in sorted(blocks.items()):
            for nb in NS:
                for shape in SHAPES:
                    key = f"NB{nb}/{shape}"
                    raw = d["cells"][key]["raw_net_us"]
                    n = len(raw[name(nb, 1)])
                    if any(len(v) != n for v in raw.values()) or n < 20:
                        invalid.append(f"B{b} {key}: sample counts {[len(v) for v in raw.values()]}")
                        continue
                    for nm, v in raw.items():
                        if not all(x > 0 and x == x for x in v):
                            invalid.append(f"B{b} {key} {nm}: non-positive or NaN sample")
                    occ = arms[name(nb, 1)]["occ"]
                    wps = 8 * occ
                    for g in (1, 2):
                        fl = floors(nb, g, wps, clk_hz)
                        per_round_floor = max(fl["mufu_us"], fl["tensor_us"]) * pairs_per_warp(shape)
                        med = statistics.median(raw[name(nb, g)])
                        if med < per_round_floor:
                            floor_viol.append(f"B{b} {key} G{g}: median {med:.2f} us < MUFU/tensor floor {per_round_floor:.2f} us")
                    for g in (1, 2):                                  # A/A: twin / control, paired by round
                        rr = [t / c for t, c in zip(raw[name(nb, g, True)], raw[name(nb, g)])]
                        m = statistics.median(rr)
                        lo, hi = xu.percentile_ci(rr)
                        aa.append({"block": b, "cell": key, "g": g, "med": m, "lo": lo, "hi": hi})
                    rr = [a / c for a, c in zip(raw[name(nb, 1)], raw[name(nb, 2)])]       # >1: grouping 2 is faster
                    rr_tw = [a / c for a, c in zip(raw[name(nb, 1, True)], raw[name(nb, 2, True)])]
                    m, (lo, hi) = statistics.median(rr), xu.percentile_ci(rr)
                    cls = "GAIN" if lo > 1 + BAND else "LOSS" if hi < 1 - BAND else "NEUTRAL"
                    cells.append({"block": b, "nb": nb, "shape": shape, "ratio_g1_over_g2": m, "ci_lo": lo, "ci_hi": hi,
                                  "ratio_twins": statistics.median(rr_tw), "class": cls, "isolated": iso[nb],
                                  "g1_us": statistics.median(raw[name(nb, 1)]), "g2_us": statistics.median(raw[name(nb, 2)]),
                                  "g1_twin_us": statistics.median(raw[name(nb, 1, True)]),
                                  "g2_twin_us": statistics.median(raw[name(nb, 2, True)]), "occ": occ, "wps": wps})
    for r in aa:
        if abs(r["med"] - 1) > AA_TOL:
            invalid.append(f"A/A B{r['block']} {r['cell']} G{r['g']}: twin/control {r['med']:.4f} outside 1 +- {AA_TOL}")
    if floor_viol:
        invalid.append("FLOOR VIOLATION (faster than the MUFU/tensor peak floor): " + "; ".join(floor_viol[:3]))
    out = {"invalid": invalid, "clk_hz": clk_hz, "aa_max_dev": max((abs(r["med"] - 1) for r in aa), default=None),
           "isolated": {str(k): v for k, v in iso.items()}, "isolation_reasons": {str(k): v for k, v in iso_why.items()}}
    if invalid or not cells:
        out["verdict"] = "INVALID"
        return out, cells, aa
    per = {}
    for nb in NS:
        for shape in SHAPES:
            cl = [c["class"] for c in cells if c["nb"] == nb and c["shape"] == shape]
            per[f"NB{nb}/{shape}"] = ("GAIN" if cl == ["GAIN", "GAIN"] else "LOSS" if cl == ["LOSS", "LOSS"]
                                      else "NEUTRAL" if cl == ["NEUTRAL", "NEUTRAL"] else "MIXED")
    out["cell_class"] = per
    iso_cells = {k: v for k, v in per.items() if iso[int(k[2:].split("/")[0])]}
    gain = [k for k, v in iso_cells.items() if v == "GAIN"]
    loss = [k for k, v in iso_cells.items() if v == "LOSS"]
    mixed = [k for k, v in iso_cells.items() if v == "MIXED"]
    out["verdict"] = ("PAIR_MIXED" if gain and loss else "PAIR_GAIN" if gain else "PAIR_LOSS" if loss
                      else "PAIR_INCONCLUSIVE" if mixed else "PAIR_NEUTRAL")
    out["gain_cells"], out["loss_cells"], out["mixed_cells"] = gain, loss, mixed
    return out, cells, aa


def op_table(res: Path, out, cells):
    """script-derived lowest-level per-op rows: kernel time, per-pair time, floors, time moved vs the removable static work."""
    sg = load_json(res / "static_gate_measure1.json")
    nsys = load_json(res / "nsys_kernels.json") or {}
    rows = []
    for nb in NS:
        for shape in SHAPES:
            cs = [c for c in cells if c["nb"] == nb and c["shape"] == shape]
            if len(cs) != 2:
                continue
            ppw = pairs_per_warp(shape)
            wps = cs[0]["wps"]
            delta = sg["sass"]["configs"][str(nb)]["delta_g1_minus_g2"] if sg else {}
            removed_instr = delta.get("_total", 0)
            for g in (1, 2):
                us = statistics.mean(c[f"g{g}_us"] for c in cs)
                fl = floors(nb, g, wps, out["clk_hz"])
                per_pair_ns = us / ppw * 1e3
                row = {"nb": nb, "shape": shape, "g": g, "kernel_us": us, "pairs_per_warp": ppw, "ns_per_pair_round": per_pair_ns,
                       "mufu_floor_ns": fl["mufu_us"] * 1e3, "tensor_floor_ns": fl["tensor_us"] * 1e3,
                       "x_mufu_floor": per_pair_ns / (fl["mufu_us"] * 1e3), "x_tensor_floor": per_pair_ns / (fl["tensor_us"] * 1e3)}
                if g == 1:
                    d_ns = (statistics.mean(c["g1_us"] for c in cs) - statistics.mean(c["g2_us"] for c in cs)) / ppw * 1e3
                    rem_ns = removed_instr * wps / ISSUE_PER_CLK_SM / out["clk_hz"] * 1e9
                    row.update({"time_moved_ns_per_round": d_ns, "removed_static_instr_per_pair": removed_instr,
                                "removed_issue_floor_ns": rem_ns, "realised_vs_removed_issue": d_ns / rem_ns if rem_ns else None})
                nk = nsys.get("cells", {}).get(f"NB{nb}/{shape}/{name(nb, g)}")
                if nk:
                    row.update({"nsys_kernel_us": nk["kernel_us_med"], "nsys_wait_before_us": nk["wait_before_us_med"],
                                "nsys_flush_us": nk["flush_us_med"]})
                rows.append(row)
    return rows


def pipes_svg(rows, path: Path):
    """inferred pipe budget per pair round for the isolated configs: boxes sized by the CLAIMED floors, next to the MEASURED time."""
    H = 30 + 30 * len(rows)
    W = 900
    mx = max(max(r["ns_per_pair_round"], r["mufu_floor_ns"]) for r in rows) if rows else 1
    sc = (W - 330) / mx
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H + 20}">',
         '<text x="5" y="14" font-size="11">XP2: per-pair-round time (MEASURED, orange) vs MUFU floor (CLAIMED, blue) and tensor floor (CLAIMED, green); one lane per arm; inferred, not an instrument trace</text>']
    for i, r in enumerate(rows):
        y = 30 + 30 * i
        s.append(f'<text x="5" y="{y + 16}" font-size="10">NB{r["nb"]} G{r["g"]} {r["shape"]}</text>')
        s.append(f'<rect x="150" y="{y}" width="{r["ns_per_pair_round"] * sc:.1f}" height="9" fill="#fdae6b"/>')
        s.append(f'<rect x="150" y="{y + 10}" width="{r["mufu_floor_ns"] * sc:.1f}" height="9" fill="#9ecae1"/>')
        s.append(f'<rect x="150" y="{y + 20}" width="{r["tensor_floor_ns"] * sc:.1f}" height="9" fill="#a1d99b"/>')
        s.append(f'<text x="{155 + r["ns_per_pair_round"] * sc:.1f}" y="{y + 9}" font-size="9">{r["ns_per_pair_round"]:.0f} ns</text>')
    s.append("</svg>")
    path.write_text("\n".join(s))


def write_outputs(res: Path, out, cells, aa):
    xu.dump(res / "verdict.json", out)
    if cells:
        with open(res / "xp2_cells.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cells[0].keys()))
            w.writeheader()
            w.writerows(cells)
    L = [f"# XP2 report (script-derived; thresholds AA_TOL={AA_TOL}, BAND={BAND})", "", f"**VERDICT: {out['verdict']}**", "",
         "CONTROLLED CONSUMER-ONLY test: QK omitted identically in both arms. A mechanism measurement, NOT a full-attention speedup and "
         "NOT a substitute for the official attention/decode checks. Summation bits differ between the arms by design.", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"]] + [""]
    L += ["## Isolation (STATIC: SASS equality of loads/MMA/stores, equal occupancy and dynamic smem)", ""]
    for nb in NS:
        L.append(f"- NB{nb}: {'ISOLATED' if out['isolated'][str(nb)] else 'CONFOUNDED (informational only, excluded from the verdict)'}"
                 + ("" if out["isolated"][str(nb)] else f" ({'; '.join(out['isolation_reasons'][str(nb)])})"))
    if "cell_class" in out:
        L += ["", "## Cells (G1 time / G2 time per block, paired by round, bootstrap 95% CI of the median; > 1 means the pair grouping is faster)", "",
              "| NB | shape | isolated | B1 ratio [CI] | B2 ratio [CI] | twins B1/B2 (A/A of the ratio) | class |", "|---|---|---|---|---|---|---|"]
        for nb in NS:
            for shape in SHAPES:
                c = {x["block"]: x for x in cells if x["nb"] == nb and x["shape"] == shape}
                L.append(f"| {nb} | {shape} | {'yes' if out['isolated'][str(nb)] else 'NO'} | "
                         f"{c[1]['ratio_g1_over_g2']:.4f} [{c[1]['ci_lo']:.4f}, {c[1]['ci_hi']:.4f}] | "
                         f"{c[2]['ratio_g1_over_g2']:.4f} [{c[2]['ci_lo']:.4f}, {c[2]['ci_hi']:.4f}] | "
                         f"{c[1]['ratio_twins']:.4f} / {c[2]['ratio_twins']:.4f} | {out['cell_class'][f'NB{nb}/{shape}']} |")
        rows = op_table(res, out, cells)
        L += ["", "## Per-operation table (MEASURED kernel time of the clean graph timing, mean of the two blocks; floors CLAIMED)", "",
              "Round = one PAIR of tiles for every warp resident on one SM (the grid is exactly one wave: SMs x occupancy CTAs). "
              "short = 256 fresh 2-tile sequences incl. state init and BF16(u/l) epilogue per sequence; long = 1024 tiles. "
              "Wait before/after the kernel (cold-L2 flush, graph launch) is in nsys_table.md when the separate pass ran.", "",
              "| NB | shape | arm | kernel us | ns / pair round | MUFU floor ns | x MUFU | tensor floor ns | x tensor | time moved G1-G2 ns | removed static instr/pair | removed-issue floor ns | realised |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['nb']} | {r['shape']} | G{r['g']} | {r['kernel_us']:.1f} | {r['ns_per_pair_round']:.0f} | {r['mufu_floor_ns']:.0f} | "
                     f"{r['x_mufu_floor']:.2f} | {r['tensor_floor_ns']:.0f} | {r['x_tensor_floor']:.2f} | "
                     + (f"{r['time_moved_ns_per_round']:.1f} | {r['removed_static_instr_per_pair']} | {r['removed_issue_floor_ns']:.1f} | "
                        + (f"{r['realised_vs_removed_issue']:.2f}" if r['realised_vs_removed_issue'] is not None else "-") + " |"
                        if r["g"] == 1 else "| | | |"))
        pipes_svg([r for r in rows if out["isolated"][str(r["nb"])]], res / "xp2_pipes.svg")
        L += ["", "Removed static instructions per pair: the G1-G2 whole-kernel SASS delta (the tail, init and epilogue are identical in both arms, so the "
              "delta is the pair body). 'realised' = measured time moved / (that many warp-instructions issued at 4 per clock per SM x resident warps): "
              "> 1 means more moved than the issue slots alone explain (latency / dependency chain), < 1 means the removed work was not on the "
              "critical resource. All floors CLAIMED; static counts STATIC.", ""]
    (res / "xp2_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    out, cells, aa = analyze(res)
    write_outputs(res, out, cells, aa)
    extra = ""
    if "cell_class" in out:
        extra = f" cells={out['cell_class']} aa_max_dev={out['aa_max_dev']:.4f}"
    elif out["invalid"]:
        extra = " " + "; ".join(out["invalid"][:3])
    print(f"XP2 VERDICT {out['verdict']}{extra}", flush=True)
    sys.exit(3 if out["verdict"] == "INVALID" else 0)


if __name__ == "__main__":
    main()
