#!/usr/bin/env python3
"""Per-pass P4 reading of h200/results/floors_b/smi.csv (KernelLab 31r ruling 2: a per-pass reading is allowed; the window of each pass is the
STEP-LOG STAMP, the one declared window source).  Step stamps = the `== <step> (...) HH:MM:SS` lines of
h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt (second resolution, printed at the START of each step, truncated to the second):
  pass i = [stamp_i, stamp_(i+1)); the last pass (gemm) runs to the end of the smi log (the log is stopped after `FLOORS DONE`, whose stamp is truncated).
Each pass slice is judged by the FROZEN tools/p4_validity.py (verdict(): VALID / INVALID / INSUFFICIENT), no re-implementation.
Also printed (descriptive): the same split with the stamps moved by +0.99 s (the truncation bound), to show how far the counts depend on the second-resolution stamps."""
import datetime as dt, json, re, sys, tempfile, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
F = ROOT / "h200/results/floors_b"
LOG = ROOT / "h200/results/windowB_2026-10-31/joblog_0735-nw-t3-floors-b.txt"
sys.path.insert(0, str(ROOT / "dev/research/timing_table/tools"))
import p4_validity as P
steps = []
for l in LOG.read_text().splitlines():
    m = re.match(r"== (\w+) \(timeout \d+s\) (\d\d:\d\d:\d\d)", l)
    if m:
        steps.append((m.group(1), dt.datetime.strptime("2026-10-31 " + m.group(2), "%Y-%m-%d %H:%M:%S")))
lines = []
for l in (F / "smi.csv").read_text().splitlines():
    try:
        lines.append((dt.datetime.strptime(l.split(",")[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), l))
    except ValueError:
        pass
def split(shift):
    out = {}
    for i, (n, t0) in enumerate(steps):
        lo = t0 + dt.timedelta(seconds=shift)
        hi = steps[i + 1][1] + dt.timedelta(seconds=shift) if i + 1 < len(steps) else dt.datetime.max
        sel = [l for t, l in lines if lo <= t < hi]
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write("\n".join(sel) + "\n")
        v = P.verdict(fh.name)
        rows = [r for r in P.parse(fh.name) if r[3] > 0]          # busy samples: clock content, also when the verdict is INSUFFICIENT
        v["busy_sm_range"] = [min(r[0] for r in rows), max(r[0] for r in rows)] if rows else None
        v["busy_slowdown_samples"] = sum(1 for r in rows if r[2] & sum(P.SLOW))
        os.unlink(fh.name)
        v["file"] = f"h200/results/floors_b/smi.csv [{lo.time()}, {'end of log' if i + 1 == len(steps) else hi.time()})"
        v["samples_in_window"] = len(sel)
        out[n] = v
    return out
main, shifted = split(0), split(0.99)
txt = ["# floors_b per-pass P4 (frozen p4_validity.verdict on the slice of smi.csv; window = step-log stamps of joblog_0735)", "",
       "| pass | window | samples | busy | SM MHz | mem MHz | slowdown-bit samples | verdict |", "|---|---|---|---|---|---|---|---|"]
for n, v in main.items():
    txt.append(f"| {n} | {v['file'].split('[', 1)[1][:-1]} | {v['samples_in_window']} | {v['n_busy']} | "
               f"{'-'.join('%g' % x for x in v['busy_sm_range']) if v['busy_sm_range'] else '-'} | {v.get('mem_min', '-')}-{v.get('mem_max', '-')} | {v['busy_slowdown_samples']} | {v['verdict']} |")
txt += ["", "Reading used by the final tables (KernelLab 31r ruling 2): graphfloor VALID -> `tt_noop` 0.476 us used; bw INSUFFICIENT -> `tt_stream` stays the job-0245 curve; "
        "gemm INSUFFICIENT (8 < 10 busy samples, frozen tool; KernelLab 31v wording); the samples present are clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples: see the table above), so it could not count even with more samples -> unused.",
        "", "Sensitivity (descriptive): all stamps moved by +0.99 s (the stamps are truncated to the second): " +
        "; ".join(f"{n} busy {v['n_busy']} {v['verdict']}" for n, v in shifted.items()), ""]
(ROOT / "dev/research/windowB_results_2026-10-31/floors_pass_split.txt").write_text("\n".join(txt))
(ROOT / "dev/research/windowB_results_2026-10-31/floors_pass_split.json").write_text(json.dumps({"stamps": [(n, str(t)) for n, t in steps], "main": main, "shift_plus_0.99s": shifted}, indent=1))
print("\n".join(txt))
