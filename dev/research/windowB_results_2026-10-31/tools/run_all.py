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
summary = []
for tag in ("floorsA", "floorsB"):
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
