#!/usr/bin/env python3
"""bf16 research test T5 (dev/research/hypotheses_bf16_proj.md section 5): bandwidth ceiling vs bytes in flight.
Reads, on stdin, the output of the MoE track's bulk-ring probe run at the bf16 weight sizes
(`bulkring_probe.py --sizes 64,36,16,8`: cp.async.bulk ring and register double buffer, CUPTI kernel spans, cold L2)
and of the h200 lab's Triton read ramp (`exp_dram.py --only dram_size`: LDG, 4 grids, 4-512 MiB), echoes it, and fits
per mode the best pure-read (W0) time at 36 and 64 MiB (qkv / pooler weight sizes): marginal TB/s = delta bytes /
delta time, intercept = t(64) - bytes(64) / marginal. The probe's own VERDICT / METRICS_JSON lines are the MoE rule at
the largest size and are renamed (BULK_*) so they do not land in this entry's metrics.

RULE (research doc): some mode >= 4.40 TB/s marginal with intercept <= 2.0 us -> H5 confirmed (bytes in flight is
the lever: lsk fed by a bulk-copy ring is a real day-2 item, no-compression 1.45-1.5x possible); every mode <= 4.25
TB/s marginal -> H5 refuted (the leaders' 1.5x is almost certainly compression: everything into H1 / lsk-cz).
Spans exclude launch overhead (the judge's event time adds ~0.5-1 us), so the intercept here is the kernel ramp only.
"""
from __future__ import annotations

import json
import re
import sys

MIB = 1 << 20
LO, HI = 36, 64


def main() -> int:
    best = {}  # (mode, size MiB) -> best W0 us
    ldg = {}   # grid label -> {size: us}
    for raw in sys.stdin:
        line = raw.rstrip("\n")
        out = line
        if line.startswith("METRICS_JSON "):
            out = "BULK_METRICS_JSON " + line[len("METRICS_JSON "):]
        elif line.startswith("VERDICT "):
            out = "BULK_MOE_RULE_" + line
        elif line.startswith("METRIC "):
            out = "BULK_" + line
        print(out, flush=True)
        m = re.match(r"\s*(\d+)MB (bulk|reg) (.*?) W0: ([0-9.]+) us", line)
        if m:
            mb, mode, cfg, us = int(m.group(1)), m.group(2), m.group(3), float(m.group(4))
            k = (mode, mb)
            if k not in best or us < best[k][0]:
                best[k] = (us, cfg)
            continue
        m = re.search(r"grid=(\d+) cold us: (.*)$", line)
        if m:
            pts = {}
            for kv in m.group(2).split():
                if ":" in kv:
                    a, b = kv.split(":", 1)
                    try:
                        pts[int(a)] = float(b)
                    except ValueError:
                        pass
            ldg[f"ldg_g{m.group(1)}"] = pts
    res = {}
    for mode in ("bulk", "reg"):
        lo, hi = best.get((mode, LO)), best.get((mode, HI))
        if lo and hi and hi[0] > lo[0]:
            marg = (HI - LO) * MIB / ((hi[0] - lo[0]) * 1e-6) / 1e12
            res[mode] = dict(marg_tbs=round(marg, 3), icpt_us=round(hi[0] - HI * MIB / (marg * 1e12) * 1e6, 2),
                             t36_us=lo[0], t64_us=hi[0], cfg64=hi[1])
    for name, pts in ldg.items():
        if 32 in pts and 64 in pts and pts[64] > pts[32]:
            marg = 32 * MIB / ((pts[64] - pts[32]) * 1e-6) / 1e12
            res[name] = dict(marg_tbs=round(marg, 3), icpt_us=round(pts[64] - 64 * MIB / (marg * 1e12) * 1e6, 2),
                             t32_us=pts[32], t64_us=pts[64])
    for mode, r in sorted(res.items()):
        print(f"T5 {mode}: marginal {r['marg_tbs']} TB/s, intercept {r['icpt_us']} us ({r})", flush=True)
    if not res:
        verdict = "NO_DATA"
    elif any(r["marg_tbs"] >= 4.40 and r["icpt_us"] <= 2.0 for r in res.values()):
        verdict = "H5_CONFIRM"
    elif all(r["marg_tbs"] <= 4.25 for r in res.values()):
        verdict = "H5_REFUTE"
    else:
        verdict = "H5_UNCLEAR"
    top = max(res.items(), key=lambda kv: kv[1]["marg_tbs"]) if res else (None, {})
    print(f"METRIC t5_verdict={verdict} t5_best_mode={top[0]} t5_best_marg_tbs={top[1].get('marg_tbs')} "
          f"t5_best_icpt_us={top[1].get('icpt_us')} t5_bulk_marg_tbs={res.get('bulk', {}).get('marg_tbs')} "
          f"t5_reg_marg_tbs={res.get('reg', {}).get('marg_tbs')}", flush=True)
    print("METRICS_JSON " + json.dumps({"t5": res}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
