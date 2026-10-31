#!/usr/bin/env python3
"""Window-B wiring only: copy every configs/windowB*/*.json once and add the ONE final floors set (KernelLab 31r ruling 2):
  achievable_source = tt-stream-v1 = the job-0245 curve (dev/research/timing_table/measured_floors_earlier/tt_stream.json)
  latency_floor     = tt-noop-v1   = window B's graphfloor pass (h200/results/floors_b/tt_noop.json, 0.476 us)
No rule/floor/label code is touched.  Paths are repo-root relative (build_table is run from the repo root).
The preface carries the provenance of each floor; `finalize.py` adds the P4 / routing / split labels."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "dev/research/windowB_results_2026-10-31"
TAG = "final"
STREAM = "dev/research/timing_table/measured_floors_earlier/tt_stream.json"
NOOP = "h200/results/floors_b/tt_noop.json"
FLOORS_TEXT = (
    "FINAL FLOOR SET (one set; KernelLab 31r ruling 2). "
    f"(1) `tt_stream` = the job-0245 curve ({STREAM}): MEASURED bw_probe read curve, cold L2, CUDA-graph replay net of the empty-graph replay; "
    "window B's own bw pass (h200/results/floors_b/bw_probe.json) is not used: P4 INSUFFICIENT in its step-stamp window (0 busy samples of the 10 required). "
    f"(2) `tt_noop` = {NOOP} = 0.476 us: window B's graphfloor pass (micro_graph_floor.py, smallest over modes 0/1/2), P4 VALID per pass "
    "(window = the step-log stamps of h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt; 17 busy samples, SM 1830 MHz constant, mem 3201 MHz constant, 0 slowdown-bit samples). "
    "(3) window B's gemm pass (h200/results/floors_b/gemm_rate.json): P4 INSUFFICIENT (8 < 10 busy samples, frozen tool); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples), so it could not count even with more samples; unused: NOT used by any table.")
ROUTING_TEXT = (
    "ROUTING BASIS (KernelLab 31r ruling 1): the byte floors of the MoE kernels in this table use the ACTUAL routing of ONE input (the judge case seed; FT-1 P1 `routing`); "
    "the IMPLIED routing (touched-expert count inverted from the judge's speed_of_light_ns) is the SOL check. Gate 1 (floor sum = reference bound within 1 %) is evaluated on the IMPLIED basis; "
    "on the ACTUAL basis gate 1 is 'n/a by construction (actual != SOL basis)'. `_shape_totals.csv` carries both floor sums and actual - implied per shape.")
for sub in ("windowB", "windowB_ft1"):
    for f in sorted((ROOT / "dev/research/timing_table/configs" / sub).glob("*.json")):
        c = json.loads(f.read_text())
        c["table"] = f"{c['table']}__{TAG}"
        c["achievable_source"] = {"kind": "stream_arm", "path": STREAM}
        c["latency_floor"] = {"kind": "noop_launch", "path": NOOP}
        routing = any(i.get("kind") == "ft1_clean" and i.get("routing") for i in c["inputs"])
        c["preface"] = (FLOORS_TEXT + (" " + ROUTING_TEXT if routing else "") + " Inputs: " + sub + "/" + f.name)
        o = OUT / "configs" / TAG / sub
        o.mkdir(parents=True, exist_ok=True)
        (o / f.name).write_text(json.dumps(c, indent=1) + "\n")
        print(o / f.name)
