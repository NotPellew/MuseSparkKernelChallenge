#!/usr/bin/env python3
"""build_table.py - the lowest-level per-operation timing table, produced by script (no human or agent writes a number).

  python3 build_table.py --config configs/sample_stack8d.json --out out/        # one config
  python3 build_table.py --sample                                               # every configs/sample_*.json
  python3 build_table.py --config c.json --out out/ --root /path/to/repo

Outputs per config (<table> = config "table"):
  <table>_numeric.csv / .md     the COMPLETE numeric table, sorted by time to gain (nominal floor), biggest first
  <table>_agent.csv / .md       grouped table: one row per kernel-phase across shapes + own rows for deviating shapes
  <table>_shape_totals.csv      per-shape totals, floor-sum check against the reference bound, nsys-vs-event check
  <table>_checks.json           machine-readable floor-sum / coverage results
Python stdlib only (numpy is not needed); see README.md for the input formats and the column definitions.
"""
import argparse
from pathlib import Path
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from tt import floors as F          # noqa: E402
from tt import grouping, inputs, table, writers   # noqa: E402
from tt.roles import shape_id        # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


PLACEHOLDERS = """

**Which columns are placeholders until window B data exists** (see README "Status of the sample inputs"):
- `floor_achievable_us`: the size-dependent streaming curve of job 0245 (dev/kb/decode_layer.md D-RF-ROOF), NOT the window-B SOL stream arm; its FLOP side equals the nominal one (no measured tensor-rate curve).
- `clean_us` where `clean_pass` says nsys: the clean node-trace split of existing window-A/earlier runs; the P1 CUDA-graph event time exists only for stack8d T1 (c7, 69.92 us). Judge-profile samples are NOT clean at all.
- phase rows: MoE c1b phases come from the existing round3z stamps (stamped arm V1s, +2.0/+3.2 us vs the clean arm); sk2 phases are ncu PC-sampling SHARES from the existing s8d_ncu SourceCounters (T1/T8/T16, descriptive only, `n/a (share only)`); attn / moe_fused / boundary / cuBLAS phases and decode stamps do not exist yet (ft_phase, stack9 stamp build).
- role table, the router-GEMM-folded-into-the-pooler assumption and the implied touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them)."""


def build(cfg, root=ROOT):
    ctx = inputs.load_config(cfg, root)
    rows, totals, checks = [], [], {}
    for sid, so in ctx.shapes.items():
        if not so.kernels:
            continue
        sol = ctx.judge_sol_ns.get(inputs.sol_key(so.case))
        sf = F.shape_floors(so.problem, so.case, sol)
        if sol is not None:
            so.judge_sol_us = sol / 1e3
        r, t, cov = table.build_shape(cfg["table"], so, sf, ctx.phases.get(sid, ()))
        rows.extend(r)
        totals.append(t)
        checks[sid] = t["_check"]
    rows = table.sort_rows(rows)
    return ctx, rows, totals, checks


def write_all(cfg, rows, totals, checks, out):
    os.makedirs(out, exist_ok=True)
    name = cfg["table"]
    numeric = [r for r in rows]
    writers.write_csv(os.path.join(out, f"{name}_numeric.csv"), numeric)
    pre = cfg.get("preface", "") + PLACEHOLDERS
    pre += ("\n\nSorted by time to gain vs the NOMINAL floor (4.8 TB/s, 989 TFLOP/s), biggest first. Phase rows are sub-rows of "
            "their kernel row (not additive). Free-text columns (why_lost / needed / how_to_cut) are empty by design: agents fill "
            "them. All other numbers are copied or computed by build_table.py from the cited files; `*_achievable` floors use the "
            "measured streaming curve (PLACEHOLDER until window B's SOL stream arm).")
    shown = [r for r in numeric]
    writers.write_md(os.path.join(out, f"{name}_numeric.md"), f"{name}: numeric table ({len(numeric)} rows)", pre, shown, limit=cfg.get("md_limit"))
    agent, labels = grouping.agent_table(numeric)
    cols = grouping.agent_columns(labels)
    writers.write_csv(os.path.join(out, f"{name}_agent.csv"), agent, cols)
    per = [(f"us@{l}", f"us@{l}") for l in labels]
    md_cols = [("kind", "row_kind"), ("role", "role"), ("phase", "phase"), ("shape", "shape"), ("why own row", "own_row_reason")] + \
              [(f"µs {l}", f"us@{l}") for l in labels] + [(f"gain {l}", f"gain_nom_us@{l}") for l in labels] + \
              [("Σ gain nom", "gain_nom_sum_us"), ("ratio med", "ratio_nom_median"), ("bind", "binding_modes"), ("moved", "time_moved_shapes")]
    writers.write_md(os.path.join(out, f"{name}_agent.md"), f"{name}: agent table ({len(agent)} rows from {len(numeric)} numeric rows)", pre, agent, cols=md_cols)
    tcols = ["table", "problem", "candidate", "shape", "tokens", "clean_us", "clean_source", "clean_pass", "bytes_floor_mb", "flop_floor_gflop",
             "floor_nominal_us", "binding_nominal", "floor_achievable_us", "verdict_nominal", "time_moved_detail"]
    writers.write_csv(os.path.join(out, f"{name}_shape_totals.csv"), totals, tcols)
    Path(os.path.join(out, f"{name}_checks.json")).write_text(json.dumps(checks, indent=1))
    return agent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--sample", action="store_true", help="build every configs/sample_*.json")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args(argv)
    cfgs = sorted(glob.glob(os.path.join(HERE, "configs", "sample_*.json"))) if a.sample else [a.config]
    if not cfgs or cfgs == [None]:
        ap.error("give --config or --sample")
    for c in cfgs:
        cfg = json.loads(Path(c).read_text())
        ctx, rows, totals, checks = build(cfg, a.root)
        agent = write_all(cfg, rows, totals, checks, a.out)
        print(f"{cfg['table']}: {len(rows)} numeric rows, {len(agent)} agent rows, {len(totals)} shapes -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
