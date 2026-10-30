#!/usr/bin/env python3
"""FT-1 P0 (CPU part): read the capability probe's outputs -> <res>/p0/capability.json. Later passes adapt to it:
  nsys_gpu_metrics  GPU_METRICS rows in gm_probe.sqlite            -> P2b runs, else skipped (recorded)
  ncu_full_node     ncu --set full --import-source yes, node mode   -> P3 node uses --set full, else MET metrics only
  ncu_full_graph    the same in --graph-profiling graph             -> P3 graph uses --set full, else MET metrics only
  counters_blocked  ERR_NVGPUCTRPERM in any ncu log                 -> every ncu step is skipped (recorded)
  python3 h200/spec/ft1/ft1_cap.py <res>/p0
"""
import json
import sys
from pathlib import Path

import ft1_gpumetrics as G
import ft1_ncu as N

d = Path(sys.argv[1])
cap = {}
db = d / "gm_probe.sqlite"
if db.exists():
    series, names = G.load(db)
    cap["nsys_gpu_metrics"] = bool(series)
    cap["gpu_metric_names"] = names[:60]
    cap["gpu_metric_samples"] = {k: len(v) for k, v in series.items()}
else:
    cap["nsys_gpu_metrics"] = False
for k in ("node", "graph"):
    log, csv_ = d / f"ncu_full_{k}.log", d / f"ncu_full_{k}.csv"
    txt = log.read_text(errors="replace") if log.exists() else ""
    rows = N.read_raw(csv_) if csv_.exists() and csv_.stat().st_size else []
    ncol = len(rows[0]) if rows else 0
    cap[f"ncu_full_{k}"] = bool(rows) and ncol > 300 and "==ERROR==" not in txt
    cap[f"ncu_full_{k}_cols"] = ncol
    cap[f"ncu_full_{k}_results"] = len(rows)
    if "ERR_NVGPUCTRPERM" in txt:
        cap["counters_blocked"] = True
cap.setdefault("counters_blocked", False)
src = d / "ncu_source.csv"
cap["ncu_import_source"] = src.exists() and src.stat().st_size > 200
(d / "capability.json").write_text(json.dumps(cap, indent=1))
print("FT1_CAP " + json.dumps({k: v for k, v in cap.items() if not isinstance(v, (list, dict))}))
