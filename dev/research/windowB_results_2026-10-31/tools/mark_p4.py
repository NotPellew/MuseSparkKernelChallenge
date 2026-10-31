#!/usr/bin/env python3
"""Scripted P4 marking of the ft2 PREFILL tables (run after gates.py). The P1 passes of ft2/prefill are INVALID under the pre-registered
P4 rule (smi_p1A: sw_power_cap 26/43 busy samples, SM 1290-1830; smi_p1B: 27/40, SM 1275-1830; h200/results/windowB_2026-10-31/p4_validity.json).
The P1 clean-event value, the A/A numbers and the nsys-vs-P1 verdict in <table>_shape_totals.csv are replaced by the INVALID marker;
a banner is added to the .md files. No other cell is touched (P2 nsys / P3 ncu of ft2 prefill have NO clock log: stated in the banner)."""
import csv, glob, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "dev/research/windowB_results_2026-10-31"
MARK = "INVALID (P4: power-capped, SM 1275-1830)"
BANNER = (f"> **{MARK}** for every FT-2 prefill P1 number (clean event, A/A, nsys-vs-P1 check): withheld from `*_shape_totals.csv`. "
          "Kernel/gap rows come from the ft2 P2 nsys node trace and the P3 ncu pass, which have NO nvidia-smi log (P4 not evaluable for them): "
          "treat them as UNVERIFIED for clock state; the P1 job of the same ft2 run was power-capped (sw_power_cap in 26/43 and 27/40 busy samples). Rerun in window C.\n\n")
n = 0
for f in sorted(glob.glob(str(R / "out_floors*/*/windowB_prefill_hard2b__*_shape_totals.csv"))):
    rows = list(csv.DictReader(open(f)))
    cols = list(rows[0])
    for r in rows:
        d = r["time_moved_detail"]
        d, k1 = re.subn(r"clean event median [\d.]+ us \(h200/results/ft2/prefill P1 process A p50.*?no profiler\)\); nsys span [-+]?[\d.]+% -> (?:OK|SPLIT DISTORTED)[^|]*",
                        f"clean event (FT-2 prefill P1): {MARK}, value withheld; nsys-vs-P1 check: not usable (P1 INVALID) ", d)
        d, k2 = re.subn(r"A/A: process B p50 [\d.]+ vs A [\d.]+ us \(\|diff\| [\d.]+ %\)", f"A/A (FT-2 P1 B vs A): {MARK}", d)
        assert k1 == 1 and k2 == 1, (f, r["shape"], k1, k2)
        r["time_moved_detail"] = d
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols); w.writeheader(); w.writerows(rows)
    n += 1
for f in sorted(glob.glob(str(R / "out_floors*/*/windowB_prefill_hard2b__*_[an]*.md"))):
    t = Path(f).read_text()
    if MARK not in t:
        i = t.index("\n", t.index("# ")) + 1
        Path(f).write_text(t[:i] + "\n" + BANNER + t[i:])
print("marked", n, "shape_totals files")
