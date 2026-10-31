#!/usr/bin/env python3
"""Floor-sum gate with the IMPLIED (SOL-inverted) touched-expert basis: the same configs (final) with ft1_clean routing:false.
Only for the gate: the ACTUAL-routing tables stay the primary ones (their floor-sum is vs the mean-based bound, see README)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
sys.path.insert(0, str(ROOT / "dev/research/timing_table"))
import build_table as B
res = []
for f in sorted((R / "configs/final/windowB_ft1").glob("*.json")):
    cfg = json.loads(f.read_text())
    for i in cfg["inputs"]:
        if i.get("kind") == "ft1_clean":
            i["routing"] = False
    ctx, rows, totals, checks = B.build(cfg, str(ROOT))
    tot = {t["shape"]: t for t in totals}
    for sid, c in checks.items():
        fs = max(c["sum_bytes"] / 4.8e12, c["sum_flops"] / 989e12) * 1e9
        res.append(dict(table=cfg["table"], shape=sid, floor_sum_ns=round(fs, 3),
                        pct=round((fs / c["sol_ns"] - 1) * 100, 3), moe_basis=c.get("moe_basis"),
                        sol_ns=round(c["sol_ns"], 3), floor_nominal_us=tot[sid]["floor_nominal_us"], floor_achievable_us=tot[sid]["floor_achievable_us"],
                        bytes_floor_mb=tot[sid]["bytes_floor_mb"],
                        gate="PASS" if abs(fs / c["sol_ns"] - 1) <= 0.01 else "FAIL"))
(R / "gates_implied_basis.json").write_text(json.dumps(res, indent=1))
for r in res: print(r["table"][:34], r["shape"][:62], r["pct"], r["gate"], r["moe_basis"][:20])
