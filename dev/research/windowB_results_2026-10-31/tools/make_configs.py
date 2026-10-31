#!/usr/bin/env python3
"""Window-B wiring only: copy every configs/windowB*/*.json twice and add the floors inputs
(achievable_source = tt-stream-v1, latency_floor = tt-noop-v1). No rule/floor/label code is touched.
  floorsA = dev/research/timing_table/measured_floors_earlier/   (EARLIER measured floors)
  floorsB = h200/results/floors_b/                                (this window's floors; floors_b smi log INVALID as a whole under P4)
Paths are repo-root relative (build_table is run from the repo root)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "dev/research/windowB_results_2026-10-31"
FL = {"floorsA": "dev/research/timing_table/measured_floors_earlier",
      "floorsB": "h200/results/floors_b"}
for tag, d in FL.items():
    for sub in ("windowB", "windowB_ft1"):
        for f in sorted((ROOT / "dev/research/timing_table/configs" / sub).glob("*.json")):
            c = json.loads(f.read_text())
            c["table"] = f"{c['table']}__{tag}"
            c["achievable_source"] = {"kind": "stream_arm", "path": f"{d}/tt_stream.json"}
            c["latency_floor"] = {"kind": "noop_launch", "path": f"{d}/tt_noop.json"}
            c["preface"] = (f"WINDOW B, floors set {tag} = {d} (never mixed with the other set). "
                            + ("floors_b: the job's smi log is INVALID as a whole under the P4 rule; only the graphfloor pass was VALID (17 busy samples, 1830, no cap). " if tag == "floorsB" else "")
                            + "Inputs: " + sub + "/" + f.name)
            o = OUT / "configs" / tag / sub
            o.mkdir(parents=True, exist_ok=True)
            (o / f.name).write_text(json.dumps(c, indent=1) + "\n")
            print(o / f.name)
