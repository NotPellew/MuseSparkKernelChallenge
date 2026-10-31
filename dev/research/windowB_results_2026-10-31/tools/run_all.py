#!/usr/bin/env python3
"""Run build_table (unchanged code) on every window-B config x floors set; record errors + unmapped kernels.
usage (repo root): python3 dev/research/windowB_results_2026-10-31/tools/run_all.py"""
import json, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
sys.path.insert(0, str(ROOT / "dev/research/timing_table"))
import build_table as B            # noqa: E402
from tt import table               # noqa: E402
B.PLACEHOLDERS = """

**Column notes (window B final tables)**:
- `floor_achievable_us`: bytes at the `tt_stream` curve named in the header (job-0245 curve), the FLOP side at the nominal 989 TFLOP/s; `achievable_basis` and `_meta.json` name the curve.
- `floor_kind` / `gain_note`: `latency` = the measured no-op launch floor of the header (`tt_noop`, 0.476 us) exceeds the row's bytes/FLOP floor; `none` = the floor is < 10 % of the row's time and no latency floor applies (the gain is a ceiling).
- `moe_floor_basis`, `touched_experts_*`: the MoE byte floor uses the ACTUAL touched experts when the table's header says ACTUAL routing; the IMPLIED count stays in its column.
- `score_*`, `gain_*_score_pct`: score-weighted extra columns (weights and times from the configured judge profile, formula of the task files; tt/score.py).
- `clean_us` and `clean_pass`: the source pass of every number; `p4_status` (last column before the free-text columns) = the P4 clock-validity status of the pass behind the row (VALID / INVALID / P4 not evaluable), see the P4 block of this header.
- phase rows: ncu PC-sampling SHARES are descriptive only (`n/a (share only)`); only stamp rows carry a gain (FT-1 rule 8), a stamp row whose A/A is above 1 % reads `not counted`.
- role table, the router-GEMM-folded-into-the-pooler assumption and the touched-expert counts are marked per row (`role_source`, `floor_note`, shape-total detail).
- `why_lost`, `needed`, `how_to_cut`: empty by design (agents fill them)."""
summary = []
for tag in ("final",):
    for sub in ("windowB", "windowB_ft1"):
        for f in sorted((R / "configs" / tag / sub).glob("*.json")):
            cfg = json.loads(f.read_text())
            out = R / f"out_{tag}" / sub
            rec = {"floors": tag, "set": sub, "config": f.name, "table": cfg["table"]}
            try:
                ctx, rows, totals, checks = B.build(cfg, str(ROOT))
                agent = B.write_all(cfg, rows, totals, checks, str(out), ctx)
                rec.update(status="OK", numeric_rows=len(rows), agent_rows=len(agent), shapes=len(totals),
                           unmapped_kernels=sorted(set(table.unmapped_kernels(rows))), out=str(out.relative_to(ROOT)))
            except Exception as e:
                rec.update(status="FAILED", error=f"{type(e).__name__}: {e}"[:400])
                rec["tb"] = traceback.format_exc().strip().splitlines()[-3:]
            print(rec["floors"], rec["set"], rec["config"], rec["status"], rec.get("error", ""), rec.get("unmapped_kernels", ""))
            summary.append(rec)
(R / "build_summary.json").write_text(json.dumps(summary, indent=1))
