"""Clean CUDA-graph event timing (the ONLY source of time numbers per spec).

1. c7 `summary.txt`: line `C7_TIME reps=200 median_us=69.92 min_us=... p10_us=...` (h200/results/c7_ncu_clock).
2. FT-1 / FT-2 P1 JSON (expected format "tt-clean-v1", see README):
   {"format": "tt-clean-v1", "candidate": "...", "problem": "...", "pass": "P1", "source": "<path/job>",
    "shapes": [{"case": {<judge case fields>}, "median_us": 73.1, "n": 1000, "iqr_us": 0.9,
                "kernels": [{"name": "...", "us": 5.1}]   # optional clean per-kernel split
                "smi": {...}}]}"""
import json
from pathlib import Path
import re


def read_c7_summary(path):
    for line in Path(path).read_text().splitlines():
        m = re.search(r"C7_TIME reps=(\d+) median_us=([\d.]+) min_us=([\d.]+)", line)
        if m:
            return dict(n=int(m.group(1)), median_us=float(m.group(2)), min_us=float(m.group(3)), file=path)
    raise ValueError(f"{path}: no C7_TIME line")


def read_clean_json(path):
    d = json.loads(Path(path).read_text())
    if d.get("format") != "tt-clean-v1":
        raise ValueError(f"{path}: expected format tt-clean-v1")
    return d
