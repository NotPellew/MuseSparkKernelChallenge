#!/usr/bin/env python3
"""XP2 v2 analysis + verdict. The rule is fixed in XP2_V2_PREREG.md (sealed by md5 before any v2 run); thresholds live in ONE place below.

  python3 xp2_analyze.py RESULTS_DIR   -> RESULTS_DIR/{xp2_cells.csv, xp2_report.md, xp2_pipes.svg, verdict.json}; last stdout line
                                          `XP2 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID.
CPU only. Strict receipts: every required file present, exact counts and key sets, finite positive samples, receipt identity (package md5s, .so
md5 across build / static / warm / timing / nsys, MINB), windowed P4 per timing block, mandatory complete nsys pass. Raw samples are never modified.

Headline = NB 1 and 2 x {short, long} (4 cells), judged on GROSS replay times; NET (minus a scalar-add-graph replay) is a robustness check.
NB 4 and 8 are informational. Language: EQUIVALENT only when a CI lies wholly inside the +-2% band; a wide CI is UNRESOLVED, never neutral.
Labels in the report: MEASURED (read from a raw file), STATIC (SASS / ptxas), CLAIMED (formula), INFERRED (no instrument).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp2_util as xu  # noqa: E402

NS = (1, 2, 4, 8)
HEADLINE = (1, 2)
SHAPES = {"short": {"nt": 2, "reps": 256}, "long": {"nt": 1024, "reps": 1}}
REPS = 200
NUM_ROWS = 16 * 7 * 2             # arms x scenarios x chains
GRAPH_ROWS = 4 * 2 * 4            # NB x shapes x arms per timing block
NSYS_REPS = 6
NSYS_CELLS = 4 * 2 * 4
EXPECT_SM, EXPECT_MEM = 1830.0, 3201.0
AA_TOL = 0.015
BAND = 0.02
MUFU_PER_CLK_SM = 16
HMMA_PER_CLK_SM = 1.0
CLK_MAX_HZ = 1.98e9
ISSUE_PER_CLK_SM = 4


def name(nb, g, twin=False):
    return f"NB{nb}_G{g}" + ("_twin" if twin else "")


def arm_names():
    return [name(nb, g, t) for nb in NS for g in (1, 2) for t in (False, True)]


def floors(nb, g, warps_per_sm, clk_hz):
    ex2 = warps_per_sm * 32 * (32 * nb + (2 if g == 1 else 1) * nb)
    mma = warps_per_sm * 32 * nb
    return {"mufu_us": ex2 / MUFU_PER_CLK_SM / clk_hz * 1e6, "tensor_us": mma / HMMA_PER_CLK_SM / clk_hz * 1e6}


def pairs_per_warp(shape):
    return SHAPES[shape]["reps"] * (SHAPES[shape]["nt"] // 2)


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def good_samples(v, n):
    return isinstance(v, list) and len(v) == n and all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in v)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_package(res: Path, invalid):
    pinned = res / "MD5SUMS.pinned"
    cur = HERE / "MD5SUMS"
    if not pinned.exists() or not cur.exists():
        invalid.append("MD5SUMS.pinned or the package MD5SUMS missing")
        return
    if pinned.read_bytes() != cur.read_bytes():
        invalid.append("MD5SUMS.pinned differs from the package MD5SUMS (the package changed during/after the run)")
    for line in cur.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            f = HERE / parts[1]
            if not f.exists() or md5(f) != parts[0]:
                invalid.append(f"package file {parts[1]} does not match its pinned md5")


def analyze(res: Path):
    invalid = []
    check_package(res, invalid)
    blocks = {b: load_json(res / f"raw_B{b}.json") for b in (1, 2)}
    for b, d in blocks.items():
        if d is None:
            invalid.append(f"raw_B{b}.json missing or unreadable")
    # ---- gate files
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
        want_minb = 1 if "minb1" in g else 2
        if d.get("minb") != want_minb:
            invalid.append(f"{g}: loaded MINB {d.get('minb')} != {want_minb}")
        if g != "static_gate_static_minb1.json":
            for nb in HEADLINE:
                s = d["sass"]["configs"].get(str(nb))
                c = d["static"]["configs"].get(str(nb))
                if not s or not c:
                    invalid.append(f"{g}: headline NB{nb} config missing")
                elif not (s["isolated"] and c["static_isolated"]):
                    invalid.append(f"{g}: headline NB{nb} not isolated: {s['reasons'] + c['reasons']}")
    # ---- numerics coverage
    for n in ("numerics_warm.json", "numerics_measure1.json", "numerics_measure2.json"):
        d = load_json(res / n)
        if d is None:
            invalid.append(f"{n} missing")
            continue
        keys = {(r.get("arm"), r.get("scenario"), r.get("chain")) for r in d["rows"]}
        if d["errors"] or len(d["rows"]) != NUM_ROWS or len(keys) != NUM_ROWS or not all(r.get("ok") is True for r in d["rows"]):
            invalid.append(f"{n}: errors {d['errors'][:2]}, rows {len(d['rows'])}/{NUM_ROWS}, unique {len(keys)}, all ok {all(r.get('ok') is True for r in d['rows'])}")
    # ---- receipt identity
    bp2, bp1 = load_json(res / "build_pins_minb2.json"), load_json(res / "build_pins_minb1.json")
    sched = load_json(res / "nsys_schedule.json")
    if not bp2 or not bp1:
        invalid.append("build_pins_minb{1,2}.json missing")
    else:
        so2 = bp2["build"]["so_md5"]
        kmd5 = md5(HERE / "xp2_kernels.cu")
        for tag, bp in (("minb2", bp2), ("minb1", bp1)):
            if bp["build"]["src_md5"] != kmd5:
                invalid.append(f"build_pins_{tag}: source md5 != package xp2_kernels.cu")
        ids = {"B1": (blocks[1] or {}).get("so_md5"), "B2": (blocks[2] or {}).get("so_md5"),
               "warm": (gates.get("static_gate_warm.json") or {}).get("so_md5"), "m1": (gates.get("static_gate_measure1.json") or {}).get("so_md5"),
               "m2": (gates.get("static_gate_measure2.json") or {}).get("so_md5"), "nsys": (sched or {}).get("so_md5")}
        for k, v in ids.items():
            if v != so2:
                invalid.append(f"receipt identity: {k} loaded .so md5 {v} != built minb2 {so2}")
        if gates.get("static_gate_static_minb1.json", {}).get("so_md5") != bp1["build"]["so_md5"]:
            invalid.append("receipt identity: static minb1 .so md5 != built minb1")
        for b in (1, 2):
            if blocks[b] and blocks[b].get("so_minb") != 2:
                invalid.append(f"B{b}: so_minb {blocks[b].get('so_minb')} != 2")
    # ---- nsys (mandatory)
    nk = load_json(res / "nsys_kernels.json")
    if nk is None or sched is None:
        invalid.append("nsys_kernels.json / nsys_schedule.json missing: the mandatory both-arm profiler pass did not complete")
    else:
        if nk.get("sequence_check") != "PASS":
            invalid.append(f"nsys sequence check: {nk.get('sequence_check')}")
        cells_n = nk.get("cells", {})
        if len(cells_n) != NSYS_CELLS or any(c.get("n") != NSYS_REPS for c in cells_n.values()):
            invalid.append(f"nsys coverage: {len(cells_n)}/{NSYS_CELLS} cells, reps {sorted({c.get('n') for c in cells_n.values()})}")
        if nk.get("trace_errors"):
            invalid.append(f"nsys trace errors: {nk['trace_errors'][:2]}")
    # ---- timing receipts, per block
    clk = {}
    cells, aa, floor_viol = [], [], []
    for b in (1, 2):
        d = blocks[b]
        p = load_json(res / f"p4_B{b}.json")
        w = load_json(res / f"clean_window_B{b}.json")
        if p is None or w is None:
            invalid.append(f"p4_B{b}.json / clean_window_B{b}.json missing")
        else:
            v = [l["verdict"] for l in p["logs"]]
            if v != ["VALID"] or p.get("expect_sm") != EXPECT_SM or p.get("expect_mem") != EXPECT_MEM:
                invalid.append(f"P4 B{b}: {v} expect {p.get('expect_sm')}/{p.get('expect_mem')} ({[l.get('reason') for l in p['logs']]})")
            else:
                clk[b] = p["logs"][0].get("sm_max")
            if d and len(w.get("windows", [])) != len(NS) * len(SHAPES):
                invalid.append(f"clean_window_B{b}: {len(w.get('windows', []))} windows")
        if d is None:
            continue
        if d.get("block") != b or d.get("reps") != REPS or d.get("graph_numeric_errors"):
            invalid.append(f"B{b}: block {d.get('block')} reps {d.get('reps')} graph errors {d.get('graph_numeric_errors', [])[:2]}")
        gk = {(r.get("arm"), r.get("shape")) for r in d.get("graph_numerics", [])}
        if len(d.get("graph_numerics", [])) != GRAPH_ROWS or len(gk) != GRAPH_ROWS or not all(r.get("ok") is True for r in d["graph_numerics"]):
            invalid.append(f"B{b}: graph numerics coverage {len(d.get('graph_numerics', []))}/{GRAPH_ROWS}")
        ov = d.get("overhead_us_before")
        if not (isinstance(ov, (int, float)) and math.isfinite(ov) and ov > 0):
            invalid.append(f"B{b}: overhead receipt {ov}")
    if True:
        for b in (1, 2):
            d = blocks[b]
            if d is None:
                continue
            arms = {a["name"]: a for a in d.get("arms", [])}
            if sorted(arms) != sorted(arm_names()):
                invalid.append(f"B{b}: arm table {sorted(arms)[:3]}")
                continue
            clk_hz = clk[b] * 1e6 if b in clk else CLK_MAX_HZ
            for nb in NS:
                for shape in SHAPES:
                    key = f"NB{nb}/{shape}"
                    cell = d["cells"].get(key)
                    if cell is None:
                        invalid.append(f"B{b} {key}: missing")
                        continue
                    names4 = [name(nb, 1), name(nb, 1, True), name(nb, 2), name(nb, 2, True)]
                    net, gross = cell.get("raw_net_us", {}), cell.get("raw_gross_us", {})
                    if sorted(net) != sorted(names4) or sorted(gross) != sorted(names4) or cell.get("reps") != REPS:
                        invalid.append(f"B{b} {key}: arm key set / reps {sorted(net)} {cell.get('reps')}")
                        continue
                    bad = [n for n in names4 if not good_samples(net[n], REPS) or not good_samples(gross[n], REPS)]
                    if bad:
                        invalid.append(f"B{b} {key}: samples not {REPS} finite positive values for {bad}")
                        continue
                    ov = d["overhead_us_before"]
                    if any(abs((g - n_) - ov) > 1e-6 for nm in names4 for g, n_ in zip(gross[nm], net[nm])):
                        invalid.append(f"B{b} {key}: gross - net != recorded overhead")
                    occ = arms[name(nb, 1)]["occ"]
                    for g in (1, 2):
                        fl = floors(nb, g, 8 * occ, clk_hz)
                        pf = max(fl["mufu_us"], fl["tensor_us"]) * pairs_per_warp(shape)
                        med = statistics.median(gross[name(nb, g)])
                        if med < pf:
                            floor_viol.append(f"B{b} {key} G{g}: median {med:.2f} us < MUFU/tensor floor {pf:.2f} us")
                    for g in (1, 2):
                        rr = [t / c for t, c in zip(gross[name(nb, g, True)], gross[name(nb, g)])]
                        aa.append({"block": b, "cell": key, "g": g, "med": statistics.median(rr)})
                    def cls(src):
                        rr = [a / c for a, c in zip(src[name(nb, 1)], src[name(nb, 2)])]
                        m, (lo, hi) = statistics.median(rr), xu.percentile_ci(rr)
                        c_ = ("GAIN" if lo > 1 + BAND else "LOSS" if hi < 1 - BAND else "EQUIVALENT" if (lo >= 1 - BAND and hi <= 1 + BAND) else "UNRESOLVED")
                        return m, lo, hi, c_
                    m, lo, hi, cg = cls(gross)
                    mn, lon, hin, cn = cls(net)
                    rr_tw = [a / c for a, c in zip(gross[name(nb, 1, True)], gross[name(nb, 2, True)])]
                    cells.append({"block": b, "nb": nb, "shape": shape, "headline": nb in HEADLINE, "ratio_g1_over_g2": m, "ci_lo": lo, "ci_hi": hi,
                                  "net_ratio": mn, "net_lo": lon, "net_hi": hin, "ratio_twins": statistics.median(rr_tw),
                                  "class_gross": cg, "class_net": cn, "class": cg if cg == cn else "UNRESOLVED",
                                  "g1_us": statistics.median(gross[name(nb, 1)]), "g2_us": statistics.median(gross[name(nb, 2)]),
                                  "g1_net_us": statistics.median(net[name(nb, 1)]), "g2_net_us": statistics.median(net[name(nb, 2)]),
                                  "occ": occ, "wps": 8 * occ, "clk_hz": clk_hz})
    for r in aa:
        if abs(r["med"] - 1) > AA_TOL:
            invalid.append(f"A/A B{r['block']} {r['cell']} G{r['g']}: twin/control {r['med']:.4f} outside 1 +- {AA_TOL}")
    if floor_viol:
        invalid.append("FLOOR VIOLATION (faster than the MUFU/tensor peak floor): " + "; ".join(floor_viol[:3]))
    out = {"invalid": invalid, "aa_max_dev": max((abs(r["med"] - 1) for r in aa), default=None), "headline_nbs": list(HEADLINE)}
    if invalid or len(cells) != 2 * len(NS) * len(SHAPES):
        out["verdict"] = "INVALID"
        if not invalid:
            out["invalid"] = ["incomplete cell set"]
        return out, cells, aa
    per = {}
    for nb in NS:
        for shape in SHAPES:
            cl = [c["class"] for c in cells if c["nb"] == nb and c["shape"] == shape]
            per[f"NB{nb}/{shape}"] = cl[0] if cl[0] == cl[1] else "BLOCK_DISAGREE"
    out["cell_class"] = per
    head = {k: v for k, v in per.items() if int(k[2:].split("/")[0]) in HEADLINE}
    gain = [k for k, v in head.items() if v == "GAIN"]
    loss = [k for k, v in head.items() if v == "LOSS"]
    out["verdict"] = ("PAIR_MIXED" if gain and loss else "PAIR_GAIN" if gain else "PAIR_LOSS" if loss
                      else "PAIR_EQUIVALENT" if all(v == "EQUIVALENT" for v in head.values()) else "PAIR_UNRESOLVED")
    out["headline_cells"] = head
    return out, cells, aa


def op_table(res: Path, cells):
    sg = load_json(res / "static_gate_measure1.json")
    nsys = load_json(res / "nsys_kernels.json") or {}
    rows = []
    for nb in NS:
        for shape in SHAPES:
            cs = [c for c in cells if c["nb"] == nb and c["shape"] == shape]
            if len(cs) != 2:
                continue
            ppw, wps, clk_hz = pairs_per_warp(shape), cs[0]["wps"], statistics.mean(c["clk_hz"] for c in cs)
            delta = sg["sass"]["configs"][str(nb)]["delta_g1_minus_g2"] if sg else {}
            for g in (1, 2):
                us = statistics.mean(c[f"g{g}_us"] for c in cs)
                fl = floors(nb, g, wps, clk_hz)
                pp = us / ppw * 1e3
                row = {"nb": nb, "shape": shape, "g": g, "kernel_us": us, "ns_per_pair_round": pp, "mufu_floor_ns": fl["mufu_us"] * 1e3,
                       "tensor_floor_ns": fl["tensor_us"] * 1e3, "x_mufu_floor": pp / (fl["mufu_us"] * 1e3), "x_tensor_floor": pp / (fl["tensor_us"] * 1e3)}
                if g == 1:
                    row["time_moved_ns"] = (statistics.mean(c["g1_us"] for c in cs) - statistics.mean(c["g2_us"] for c in cs)) / ppw * 1e3
                    row["static_delta_instr"] = delta.get("_total", 0)
                    row["removed_issue_floor_ns"] = delta.get("_total", 0) * wps / ISSUE_PER_CLK_SM / clk_hz * 1e9
                nkc = nsys.get("cells", {}).get(f"NB{nb}/{shape}/{name(nb, g)}")
                if nkc:
                    row.update({"nsys_kernel_us": nkc["kernel_us_med"], "nsys_wait_before_us": nkc["wait_before_us_med"],
                                "nsys_flush_us": nkc["flush_us_med"], "nsys_wait_after_us": nkc["wait_after_us_med"]})
                rows.append(row)
    return rows


def pipes_svg(rows, path: Path):
    H = 30 + 30 * len(rows)
    W = 900
    mx = max((max(r["ns_per_pair_round"], r["mufu_floor_ns"]) for r in rows), default=1)
    sc = (W - 330) / mx
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H + 20}">',
         '<text x="5" y="14" font-size="11">XP2 per-pair-round time (MEASURED, orange) vs MUFU floor (CLAIMED, blue) and tensor floor (CLAIMED, green); one row per arm; INFERRED comparison, not a stream trace</text>']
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
    L = [f"# XP2 v2 report (script-derived; AA_TOL={AA_TOL}, BAND={BAND}, headline NB {list(HEADLINE)} x {list(SHAPES)})", "",
         f"**VERDICT: {out['verdict']}**", "",
         "CONTROLLED CONSUMER-ONLY test (QK omitted identically). A mechanism measurement, NOT a full-attention speedup and NOT a substitute for the official "
         "attention/decode checks. Summation bits and the BF16 rounding scale of P differ between the arms by design. PAIR_EQUIVALENT is the only closure-grade "
         "outcome and means every headline CI lies wholly inside +-2%; PAIR_UNRESOLVED means the data cannot say.", ""]
    if out["invalid"]:
        L += ["## INVALID reasons"] + [f"- {x}" for x in out["invalid"]] + [""]
    if "cell_class" in out:
        L += ["## Cells (gross G1 time / G2 time, paired by round, bootstrap 95% CI of the median; > 1 means grouping 2 is faster)", "",
              "| NB | shape | headline | B1 ratio [CI] | B2 ratio [CI] | net B1 / B2 | twins B1/B2 | class (B1, B2) |", "|---|---|---|---|---|---|---|---|"]
        for nb in NS:
            for shape in SHAPES:
                c = {x["block"]: x for x in cells if x["nb"] == nb and x["shape"] == shape}
                L.append(f"| {nb} | {shape} | {'YES' if nb in HEADLINE else 'info'} | {c[1]['ratio_g1_over_g2']:.4f} [{c[1]['ci_lo']:.4f}, {c[1]['ci_hi']:.4f}] | "
                         f"{c[2]['ratio_g1_over_g2']:.4f} [{c[2]['ci_lo']:.4f}, {c[2]['ci_hi']:.4f}] | {c[1]['net_ratio']:.4f} / {c[2]['net_ratio']:.4f} | "
                         f"{c[1]['ratio_twins']:.4f} / {c[2]['ratio_twins']:.4f} | {out['cell_class'][f'NB{nb}/{shape}']} ({c[1]['class']}, {c[2]['class']}) |")
        rows = op_table(res, cells)
        L += ["", "## Per-operation table (MEASURED gross kernel time of the clean graph timing, mean of the two blocks; floors CLAIMED; static delta STATIC)", "",
              "Round = one PAIR of tiles for every warp resident on one SM. short includes per-sequence init and epilogue. nsys columns come from the separate profiled pass.", "",
              "| NB | shape | arm | kernel us | ns / pair round | MUFU floor ns | x MUFU | tensor floor ns | x tensor | time moved G1-G2 ns | static delta instr (whole kernel) | issue floor of that delta ns (CLAIMED) | nsys kernel us | nsys wait before us | nsys wait after us |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['nb']} | {r['shape']} | G{r['g']} | {r['kernel_us']:.1f} | {r['ns_per_pair_round']:.0f} | {r['mufu_floor_ns']:.0f} | {r['x_mufu_floor']:.2f} | "
                     f"{r['tensor_floor_ns']:.0f} | {r['x_tensor_floor']:.2f} | "
                     + (f"{r['time_moved_ns']:.1f} | {r['static_delta_instr']} | {r['removed_issue_floor_ns']:.1f} |" if r["g"] == 1 else "| | |")
                     + f" {r.get('nsys_kernel_us', '')} | {r.get('nsys_wait_before_us', '')} | {r.get('nsys_wait_after_us', '')} |")
        pipes_svg([r for r in rows if r["nb"] in HEADLINE], res / "xp2_pipes.svg")
        L += ["", "The static delta is the G1-G2 whole-kernel SASS delta (source differs only in the pair body); it is NOT a measured dynamic instruction count and the "
              "table assigns it no causal issue time.", ""]
    (res / "xp2_report.md").write_text("\n".join(L) + "\n")


def main():
    res = Path(sys.argv[1])
    try:
        out, cells, aa = analyze(res)
    except Exception as e:  # noqa: BLE001 - a malformed receipt is INVALID, never a crash into a verdict
        out, cells, aa = {"invalid": [f"analyzer exception on a malformed receipt: {type(e).__name__}: {e}"], "verdict": "INVALID", "aa_max_dev": None}, [], []
    write_outputs(res, out, cells, aa)
    extra = ""
    if "cell_class" in out:
        extra = f" cells={out['headline_cells']} aa_max_dev={out['aa_max_dev']:.4f}"
    elif out["invalid"]:
        extra = " " + "; ".join(out["invalid"][:3])
    print(f"XP2 VERDICT {out['verdict']}{extra}", flush=True)
    sys.exit(3 if out["verdict"] == "INVALID" else 0)


if __name__ == "__main__":
    main()
