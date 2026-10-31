#!/usr/bin/env python3
"""Final tables of window B -> dev/research/windowB_results_2026-10-31/final/  (desk only; run last by run_pipeline.sh).

Reads out_final/ (build_table output, prefill already marked by mark_p4.py), gates.json, gates_implied_basis.json, floors_pass_split.json.
Applies KernelLab 31r rulings 1, 3, 5 as POST-PROCESSING of the generated files (no build_table / p4_validity.py change):
  1 routing: shape_totals + checks.json get the ACTUAL floor sums (the table's floor columns), the IMPLIED floor sums (the SOL check), actual - implied,
            gate 1 on the implied basis, and "n/a by construction (actual != SOL basis)" for gate 1 on the actual basis
  3 bf16:   `offset_us` = P1 clean event - nsys span per shape (shape_totals, checks.json) + the free regression over the 30 shapes (bf16_offset_regression.json)
  5 P4:     every pass behind a number gets a status from the FROZEN tools/p4_validity.py (verdict()) or "P4 not evaluable (...)", never VALID without a log it can read;
            numeric / agent CSV get a `p4_status` column (before the free-text columns), shape_totals + checks.json a `p4_status` per shape, the md files a header block.
No reasons, no recommendations are written."""
import csv, glob, json, math, re, shutil, sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
sys.path.insert(0, str(ROOT / "dev/research/timing_table/tools"))
import p4_validity as P4                                           # frozen (d6ec8217): imported, never edited

TABLES = {   # final name -> (out_final subdir, build_table table name without suffix)
    "bf16": ("windowB", "windowB_bf16_r13hybrid"),
    "prefill": ("windowB", "windowB_prefill_hard2b"),
    "attention": ("windowB_ft1", "windowB_ft1_attention_hard3"),
    "decode_v2bw4": ("windowB_ft1", "windowB_ft1_decode_v2bw4"),
    "decode_stack10": ("windowB_ft1", "windowB_ft1_decode_stack10"),
    "moe": ("windowB_ft1", "windowB_ft1_moe_c1b"),
}
SUFFIX = "__final"
NA_G1 = "n/a by construction (actual != SOL basis)"
RESID_LABEL = "descriptive, cross-pass (includes stamp overhead and A/A noise up to 1.7 %)"
# KernelLab 31v rulings 1 (P2 nsys node source label; stamp residual rows = descriptive, cross-pass): TEXT-ONLY relabels of the generated cells, no number changes
RELABEL = [
    ("(kernel_clean_us = P2 node duration of the cand side)",
     "(kernel_clean_us source = P2 nsys node: node duration of the cand side, unstamped arm; not a P1 clean time)"),
    ("clean event time (unstamped arm) minus the stamped phases' sum",
     f"P2 nsys node time (unstamped arm) minus the stamped phases' sum; {RESID_LABEL}"),
    (":: clean event time minus stamped window", f":: P2 nsys node time minus stamped window ({RESID_LABEL})"),
    # T3 2026-10-31: the generated verdict cell named untested causes ("launch ramp"); the blind reviewers must see no cause in the table
    ("n/a (measurement-basis residual: launch ramp, stamp overhead)", "n/a (measurement-basis residual; cause not tested)"),
]


def relabel(text):
    for a, b in RELABEL:
        text = text.replace(a, b)
    return text
FINAL = R / "final"


# ------------------------------------------------------------------------------------------------ P4 status of a pass
_V = {}
def log_verdict(rel):
    """frozen-tool verdict string of one smi log, or 'P4 not evaluable (...)' when the tool cannot read it / the file is missing"""
    if rel in _V:
        return _V[rel]
    p = ROOT / rel
    if not p.exists():
        r = f"P4 not evaluable (no clock log: {rel} does not exist)"
    elif not P4.parse(p):
        r = f"P4 not evaluable (log format the frozen p4_validity.py cannot read: no util / mem-clock columns; {rel})"
    else:
        v = P4.verdict(p)
        r = f"{v['verdict']} ({rel}: {v['n_busy']} busy samples; {v['reason']})"
    _V[rel] = r
    return r


def ncu_note(s):
    return s if s.startswith("P4 not") else s + "; ncu pass: its clock log never gates (ncu numbers are not time)"


def p4_of(src):
    """source path (clean_source / phase_split_source / sources cell) -> P4 status of the pass behind it"""
    src = src.strip()
    if not src:
        return ""
    m = re.match(r"h200/results/ft2/(bf16|prefill)/(kernels_n|gaps_n|shapes_n)\.csv", src)
    if m:
        return f"P4 not evaluable (FT-2 {m.group(1)} P2 nsys pass: no nvidia-smi log)"
    m = re.match(r"h200/results/ft2/(bf16|prefill)/phase_\w+_p3\.csv", src)
    if m:
        return f"P4 not evaluable (FT-2 {m.group(1)} P3 ncu pass: no nvidia-smi log; ncu numbers are not time)"
    m = re.match(r"h200/results/ft_phase/(\w+)/", src)
    if m:
        return f"P4 not evaluable (ft_phase {m.group(1)} nsys / ncu pass: no nvidia-smi log)"
    m = re.match(r"h200/results/ft2/(bf16|prefill)/(time_[AB]\.jsonl|smi_p1[AB]\.csv)", src)
    if m:
        return " ; ".join(log_verdict(f"h200/results/ft2/{m.group(1)}/smi_p1{x}.csv") for x in "AB")
    m = re.match(r"h200/results/ft1/phase_split/(\w+)/(board|cand)/(kernels_n|gaps_n|shapes_n)\.csv", src)
    if m:
        return log_verdict(f"h200/results/ft1/{m.group(1)}/p2/clk_nsys_{m.group(2)}.csv")
    m = re.match(r"h200/results/ft1/phase_split/(\w+)/(board|cand)/phase_.*\.csv", src)
    if m:
        return ncu_note(log_verdict(f"h200/results/ft1/{m.group(1)}/p3/clk_ncu_node.csv"))
    m = re.match(r"h200/results/ft1/decode/p1/stamps_s10", src)
    if m:
        return log_verdict("h200/results/ft1/decode/p1/clk_stamps_s10.csv")
    m = re.match(r"h200/results/ft1/moe/p1(/stp_|$)", src) or re.match(r"h200/results/ft1/phase_split/moe/phases_stamps", src)
    if m:
        return " ; ".join(log_verdict(f"h200/results/ft1/moe/p1/clk_stp_ft1{x}.csv") for x in "ab")
    m = re.match(r"h200/results/ft1/(\w+)/p1/time_(main|aa)\.json", src)
    if m:
        return " ; ".join(log_verdict(f"h200/results/ft1/{m.group(1)}/p1/clk_{k}.csv") for k in ("main", "aa"))
    if src.startswith("problems/") and src.endswith(".json"):
        return "n/a (judge profile: reference bound only)"
    return "P4 status unknown for this source"


def p1_status(detail):
    """P4 status of the P1 clean event named in a shape-total `time_moved_detail` ('' when the detail has no P1 event)"""
    if "clean event median" not in detail:
        return ""
    m = re.search(r"h200/results/ft2/(bf16|prefill) P1", detail)
    if m:
        return p4_of(f"h200/results/ft2/{m.group(1)}/time_A.jsonl")
    m = re.search(r"h200/results/ft1/(\w+)/p1/time_main\.json", detail)
    return p4_of(f"h200/results/ft1/{m.group(1)}/p1/time_main.json") if m else "P4 status unknown for this P1 source"


def p4_cell(cell):
    out = []
    for s in re.split(r"\s;\s", cell):
        v = p4_of(s)
        if v and v not in out:
            out.append(v)
    return " || ".join(out) if out else "n/a"


# ------------------------------------------------------------------------------------------------ helpers
def read_csv(p):
    with open(p, newline="") as fh:
        rd = csv.DictReader(fh)
        return list(rd), rd.fieldnames


def write_csv(p, rows, cols):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def ols(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return dict(n=n, slope=None, intercept=None, r2=None, slope_stderr=None, x_mean=mx, x_min=min(x), x_max=max(x),
                    degenerate="the regressor is constant (zero variance): the regression is not defined")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    syy = sum((b - my) ** 2 for b in y)
    slope = sxy / sxx
    icpt = my - slope * mx
    ssr = sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y))
    se = math.sqrt(ssr / (n - 2) / sxx) if n > 2 and sxx else float("nan")
    return dict(n=n, slope=slope, intercept=icpt, r2=(sxy * sxy / (sxx * syy)) if sxx and syy else float("nan"), slope_stderr=se,
                x_mean=mx, x_min=min(x), x_max=max(x))


def ols2(x1, x2, y):
    """y ~ a + b1 x1 + b2 x2 (normal equations, 3x3)"""
    n = len(y)
    X = [[1.0, a, b] for a, b in zip(x1, x2)]
    A = [[sum(r[i] * r[j] for r in X) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * yy for r, yy in zip(X, y)) for i in range(3)]
    for i in range(3):                                       # gaussian elimination
        p = max(range(i, 3), key=lambda k: abs(A[k][i]))
        A[i], A[p], v[i], v[p] = A[p], A[i], v[p], v[i]
        for k in range(i + 1, 3):
            f = A[k][i] / A[i][i]
            A[k] = [a - f * b for a, b in zip(A[k], A[i])]
            v[k] -= f * v[i]
    b = [0.0] * 3
    for i in (2, 1, 0):
        b[i] = (v[i] - sum(A[i][j] * b[j] for j in range(i + 1, 3))) / A[i][i]
    my = sum(y) / n
    ssr = sum((yy - (b[0] + b[1] * r[1] + b[2] * r[2])) ** 2 for r, yy in zip(X, y))
    sst = sum((yy - my) ** 2 for yy in y)
    return dict(n=n, intercept=b[0], slope_x1=b[1], slope_x2=b[2], r2=1 - ssr / sst)


# ------------------------------------------------------------------------------------------------ main
def main():
    FINAL.mkdir(exist_ok=True)
    for f in FINAL.glob("*"):
        if f.is_file():
            f.unlink()
    gates = json.loads((R / "gates.json").read_text())
    implied = {(g["table"], g["shape"]): g for g in json.loads((R / "gates_implied_basis.json").read_text())}
    pass_split = json.loads((R / "floors_pass_split.json").read_text())
    p4_tables = {}
    out_files = []
    bf16_off = None

    for name, (sub, base) in TABLES.items():
        tname = base + SUFFIX
        d = R / "out_final" / sub
        num, ncols = read_csv(d / f"{tname}_numeric.csv")
        agt, acols = read_csv(d / f"{tname}_agent.csv")
        tot, tcols = read_csv(d / f"{tname}_shape_totals.csv")
        chk = json.loads((d / f"{tname}_checks.json").read_text())
        gt = {g["shape"]: g for g in gates if g["table"] == tname}
        n_nodes = {}
        for r in num:
            if r["op_type"] == "kernel":
                n_nodes[r["shape"]] = n_nodes.get(r["shape"], 0) + 1
        has_routing = any(str(c.get("moe_basis", "")).startswith("ACTUAL") for c in chk.values())
        p4_sources = {}

        # ---- shape totals / checks
        new_cols = ["floor_basis_routing", "sol_check_basis", "floor_sum_actual_nominal_us", "floor_sum_implied_nominal_us", "actual_minus_implied_nominal_us",
                    "floor_sum_actual_achievable_us", "floor_sum_implied_achievable_us", "actual_minus_implied_achievable_us",
                    "reference_bound_us", "gate1_actual_basis", "gate1_sol_check", "gate1_sol_check_pct", "gate2_nsys_vs_p1", "offset_us", "p4_status"]
        for t in tot:
            sid = t["shape"]
            c = chk[sid]
            g = gt[sid]
            mb = str(c.get("moe_basis") or "")
            t["reference_bound_us"] = round(c["sol_ns"] / 1e3, 3) if c.get("sol_ns") else ""
            if has_routing:
                im = implied[(tname, sid)]
                a_nom, a_ach = float(t["floor_nominal_us"]), float(t["floor_achievable_us"])
                t["floor_basis_routing"] = "ACTUAL routing (ONE input: the judge case seed; FT-1 P1 routing) = the floor columns of this table"
                t["sol_check_basis"] = "IMPLIED routing (touched experts inverted from the judge speed_of_light_ns) = the SOL check"
                t["floor_sum_actual_nominal_us"] = a_nom
                t["floor_sum_implied_nominal_us"] = im["floor_nominal_us"]
                t["actual_minus_implied_nominal_us"] = round(a_nom - float(im["floor_nominal_us"]), 4)
                t["floor_sum_actual_achievable_us"] = a_ach
                t["floor_sum_implied_achievable_us"] = im["floor_achievable_us"]
                t["actual_minus_implied_achievable_us"] = round(a_ach - float(im["floor_achievable_us"]), 4)
                t["gate1_actual_basis"] = NA_G1
                t["gate1_sol_check"] = im["gate"]
                t["gate1_sol_check_pct"] = im["pct"]
                c["routing"] = dict(floor_basis="ACTUAL (judge case seed, one input)", sol_check_basis="IMPLIED (SOL-inverted)",
                                    floor_sum_actual_nominal_us=a_nom, floor_sum_implied_nominal_us=im["floor_nominal_us"],
                                    actual_minus_implied_nominal_us=t["actual_minus_implied_nominal_us"],
                                    floor_sum_actual_achievable_us=a_ach, floor_sum_implied_achievable_us=im["floor_achievable_us"],
                                    actual_minus_implied_achievable_us=t["actual_minus_implied_achievable_us"],
                                    touched_experts_actual=c.get("touched_actual"), touched_experts_implied=c.get("touched_implied"))
                c["gate1"] = dict(actual_basis=NA_G1, sol_check_implied=im["gate"], sol_check_implied_pct=im["pct"])
            else:
                t["floor_basis_routing"] = ("n/a (no routing input)" if not mb or mb == "None" else mb[:60])
                t["sol_check_basis"] = "reference bound (judge speed_of_light_ns)"
                for k in ("floor_sum_actual_nominal_us", "floor_sum_implied_nominal_us", "actual_minus_implied_nominal_us",
                          "floor_sum_actual_achievable_us", "floor_sum_implied_achievable_us", "actual_minus_implied_achievable_us"):
                    t[k] = ""
                t["gate1_actual_basis"] = "n/a (no actual-routing floor in this table)"
                t["gate1_sol_check"] = g["gate_floor_sum"]
                t["gate1_sol_check_pct"] = g["floor_sum_vs_sol_pct"]
                c["gate1"] = dict(sol_check=g["gate_floor_sum"], pct=g["floor_sum_vs_sol_pct"])
            t["gate2_nsys_vs_p1"] = g["gate_nsys_vs_p1"] if not g["p1_valid"].startswith("INVALID") else "not usable (P1 INVALID)"
            t["offset_us"] = g["offset_us"] if (name == "bf16" and g["offset_us"] is not None) else ""
            t["p4_status"] = f"clean_us ({t['clean_pass'][:40]}): {p4_of(t['clean_source'])}"
            p1s = p1_status(t["time_moved_detail"])
            if p1s:
                t["p4_status"] += f" || P1 clean event (time_moved_detail): {p1s}"
            if g["p1_valid"].startswith("INVALID"):
                t["p4_status"] += " || P1 clean event / A/A / nsys-vs-P1: INVALID (P4: power-capped, SM 1275-1830), withheld"
            c["gate2"] = dict(nsys_vs_p1_pct=g["nsys_vs_p1_pct"], verdict=t["gate2_nsys_vs_p1"], p1_clean_us=g["p1_clean_us"], nsys_span_us=g["nsys_span_us"],
                              offset_us=t["offset_us"] if t["offset_us"] != "" else None, label=("SPLIT DISTORTED" if g["gate_nsys_vs_p1"] == "SPLIT DISTORTED" else g["gate_nsys_vs_p1"]))
            c["p4_status"] = t["p4_status"]
            p4_sources.setdefault(t["clean_source"], p4_of(t["clean_source"]))
        if name == "bf16":
            rows = [(g["nsys_span_us"], n_nodes[g["shape"]], g["offset_us"], g["p1_clean_us"]) for g in gt.values()]
            span, nn, off, p1 = ([r[i] for r in rows] for i in range(4))
            rel = [100 * o / s for o, s in zip(off, span)]
            bf16_off = dict(
                what="offset_us = P1 clean event (process A p50 minus replay overhead) - nsys span (first kernel start -> last kernel end), per shape; free regression over the 30 bf16 shapes, no timing changed",
                n_shapes=len(rows), offset_us=dict(mean=sum(off) / len(off), min=min(off), max=max(off),
                                                   sd=math.sqrt(sum((o - sum(off) / len(off)) ** 2 for o in off) / (len(off) - 1))),
                offset_vs_nsys_span_us=ols(span, off), offset_vs_node_count=ols([float(n) for n in nn], off),
                p1_vs_nsys_span=ols(span, p1),
                offset_pct_of_p1=dict(mean=sum(rel) / len(rel), min=min(rel), max=max(rel)),
                node_count=dict(min=min(nn), max=max(nn), definition="kernel rows (op_type kernel, aux nodes included) of the shape in the numeric table"),
                shapes=[dict(shape=g["shape"], nsys_span_us=g["nsys_span_us"], p1_clean_us=g["p1_clean_us"], offset_us=g["offset_us"], nodes=n_nodes[g["shape"]]) for g in gt.values()])
        for t in tot:
            t.pop("_check", None)
        tcols2 = tcols + [c for c in new_cols if c not in tcols]

        # ---- numeric / agent csv: p4_status before the free-text columns
        for r in num:
            r["p4_status"] = p4_cell(" ; ".join(x for x in (r["clean_source"], r["phase_split_source"]) if x))
        for r in agt:
            r["p4_status"] = p4_cell(r.get("sources", ""))
        for r in num + agt:                       # label-only: P2 nsys node source + "descriptive, cross-pass" (after p4_cell, which reads the source paths)
            for k, v in r.items():
                if isinstance(v, str) and v:
                    r[k] = relabel(v)
        n_resid = sum(1 for r in num if r["op_type"] == "residual")
        def ins(cols):
            i = cols.index("why_lost")
            return cols[:i] + ["p4_status"] + cols[i:]
        write_csv(FINAL / f"{name}_numeric.csv", num, ins(ncols))
        write_csv(FINAL / f"{name}_agent.csv", agt, ins(acols))
        write_csv(FINAL / f"{name}_shape_totals.csv", tot, tcols2)
        (FINAL / f"{name}_checks.json").write_text(json.dumps(chk, indent=1))
        p4_tables[name] = dict(table=tname, clean_us_sources=p4_sources,
                               statuses=sorted({r["p4_status"] for r in num} | {t["p4_status"] for t in tot}))

        # ---- md files: header block after the title
        block = ["**LABELS (windowB final tables, post-processed by tools/finalize.py)**", ""]
        if has_routing:
            block += [f"- Routing: the floor columns use the ACTUAL routing of ONE input (the judge case seed); the IMPLIED routing is the SOL check. Gate 1 (floor sum vs the reference bound, 1 %) is evaluated on the IMPLIED basis "
                      f"({sum(1 for t in tot if t['gate1_sol_check'] == 'PASS')}/{len(tot)} PASS); on the ACTUAL basis gate 1 reads `{NA_G1}`. "
                      "`_shape_totals.csv` has actual and implied floor sums and actual - implied per shape."]
        if name == "bf16":
            block += ["- Gate 2 (nsys span vs P1 clean within 3 %): the label stays `SPLIT DISTORTED` in all 30 shapes; `offset_us` (P1 - nsys span) is a column of `_shape_totals.csv`; "
                      "the regression over the 30 shapes is in the README and `bf16_offset_regression.json`."]
        if n_resid:
            block += [f"- Stamp residual rows (`op_type` residual, {n_resid}): `kernel_clean_us` of the stamp entries = the **P2 nsys node** duration of the cand side (unstamped arm; FT-1 P1 has whole-graph times only, no per-kernel time; "
                      "the FT-1 GATE_NSYS agreement (24/24 within 3 %) holds at whole-graph level, not per kernel). The residual = P2 nsys node - (PDL wait + work) of the stamped window compares two passes: "
                      f"{RESID_LABEL}. It is not an unexplained or reclaimable time."]
        if name == "prefill":
            block += ["- Role `attn`: the regex `attn_prep_kernel<` (tt/roles.py) maps every template instantiation to `attn`, i.e. `<1>` as well as `<2>` (same family as `attn_prep2_kernel`: same call site, arguments and output layout; MEASURED in README section 3); "
                      "in this trace only `<2>` ran. Rows of the ncu-share phases that the grouping does not emit (members of a group row, and ncu blocks not found in kernels_n.csv) are in the SEPARATE descriptive file "
                      "`prefill_dropped_share_rows.csv` (outside this CSV, not part of `table_md5`)."]
        block += ["- `p4_status` (CSV column before the free-text columns; md: look up the source path in the list below): P4 clock-validity status of the pass behind each number; "
                  "`VALID` / `INVALID` come from the frozen tools/p4_validity.py on the pass's own nvidia-smi log; `P4 not evaluable` = no log, or a format the frozen tool cannot read. Never read `P4 not evaluable` as VALID.",
                  "- Pass status behind this table:"]
        for s in sorted({p4_of(x) for r in num for x in re.split(r"\s;\s", r["clean_source"] + " ; " + r["phase_split_source"]) if x} - {""}):
            block.append(f"  - {s}")
        for kind in ("numeric", "agent"):
            p = d / f"{tname}_{kind}.md"
            t = p.read_text().split("\n", 1)
            (FINAL / f"{name}_{kind}.md").write_text(relabel(t[0] + "\n\n" + "\n".join(block) + "\n" + (t[1] if len(t) > 1 else "")))

    # ---- extra files
    (FINAL / "bf16_offset_regression.json").write_text(json.dumps(bf16_off, indent=1))
    fin_gates = []
    for g in gates:
        key = next((n for n, (s, b) in TABLES.items() if b + SUFFIX == g["table"]), None)
        if key is None:
            continue
        r = dict(g, final_table=key)
        im = implied.get((g["table"], g["shape"]))
        if im:
            r.update(gate1_actual_basis=NA_G1, gate1_sol_check_implied=im["gate"], gate1_sol_check_implied_pct=im["pct"],
                     floor_sum_actual_nominal_us=g["floor_sum_ns"] / 1e3, floor_sum_implied_nominal_us=im["floor_nominal_us"])
        fin_gates.append(r)
    (FINAL / "gates.json").write_text(json.dumps(fin_gates, indent=1))
    (FINAL / "p4_status.json").write_text(json.dumps(dict(
        rule="P4 clock validity (frozen tools/p4_validity.py d6ec8217); 'P4 not evaluable' = no log or a format the tool cannot read (KernelLab 31r ruling 5)",
        tables=p4_tables, floors_b_per_pass=pass_split["main"], measurement_only_jobs=measurement_p4()), indent=1))
    shutil.copy(R / "out_final/prefill_dropped_share_rows.csv", FINAL / "prefill_dropped_share_rows.csv")    # descriptive, outside the agent CSV (tools/prefill_dropped_share.py)
    shutil.copy(R / "floors_compare.md", FINAL / "floors_curves.md")
    shutil.copy(R / "floors_pass_split.txt", FINAL / "floors_pass_p4.md")
    manifest()
    print("final tables:", ", ".join(TABLES))


def manifest():
    L = ["# MANIFEST: dev/research/windowB_results_2026-10-31/final/ (md5 of every file; written by tools/finalize.py, rebuilt by tools/run_pipeline.sh)", "",
         "`table_md5` of the blind reviewers' prompt = the md5 of the `*_agent.csv` of the table under review (listed first):", "",
         "| table | `table_md5` (= md5 of `<table>_agent.csv`) |", "|---|---|"]
    L += [f"| {n} | {md5(FINAL / (n + '_agent.csv'))} |" for n in TABLES]
    L += ["", "`prefill_dropped_share_rows.csv` is DESCRIPTIVE and lies outside every agent CSV (ncu-share rows the grouping does not emit; not part of any `table_md5`).", "",
          "| file | md5 | bytes |", "|---|---|---|"]
    for f in sorted(FINAL.glob("*")):
        if f.name != "MANIFEST.md":
            L.append(f"| {f.name} | {md5(f)} | {f.stat().st_size} |")
    (FINAL / "MANIFEST.md").write_text("\n".join(L) + "\n")


def measurement_p4():
    """A1 / M1 / F1 clock logs: through the frozen tool; unreadable or missing -> 'P4 not evaluable'"""
    out = {}
    for job, logs in {"A1": ["h200/results/a1_attn_stamps/clk_p1.csv", "h200/results/a1_attn_stamps/clk_p2.csv"],
                      "M1": ["h200/results/m1_moe_ncu/clk_bs32.csv", "h200/results/m1_moe_ncu/clk_bs256.csv", "h200/results/m1_moe_ncu/clk_time_bs256.csv"],
                      "F1": []}.items():
        out[job] = [log_verdict(l) for l in logs] or ["P4 not evaluable (no clock log exists for this job)"]
    return out


if __name__ == "__main__":
    main()
