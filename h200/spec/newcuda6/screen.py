#!/usr/bin/env python3
"""NEWCUDA_6 step 2 driver: run the SASS screen (np6_sass.py build) for every (file, flag variant) pair in parallel.
Compile-only, no GPU: safe on the CPU lane. usage: python3 h200/spec/newcuda6/screen.py [--par 8] [--only moe,attn,decmo]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = "h200/results/spec/newcuda6/sass"

FILES = {
    "moe": "problems/moe_w4a16/rebase/cand_vj_hard3.py",
    "attn": "problems/attention_decode/rebase/cand_vj_hard3.py",
    "decmo": "problems/decode_layer/rebase/cand_vj_np2b.py",
}

# tag -> (extra flags, flag token to drop from the file's own list)
VARIANTS = {
    "base": ("", ""),
    "expopt": ("-Xptxas --allow-expensive-optimizations=true", ""),
    "o3": ("-Xptxas -O3", ""),
    "rul10": ("-Xptxas --register-usage-level=10", ""),
    "rul8": ("-Xptxas --register-usage-level=8", ""),
    "rul3": ("-Xptxas --register-usage-level=3", ""),
    "rul0": ("-Xptxas --register-usage-level=0", ""),
    "ved": ("-Xptxas -O3 --extra-device-vectorization", ""),
    "dlcmcg": ("-Xptxas -dlcm=cg", ""),
    "dlcmca": ("-Xptxas -dlcm=ca", ""),
    "nline": ("-Xptxas -O3", "-lineinfo"),
    "nndebug": ("-Xptxas -O3 -DNDEBUG", ""),
    "split8": ("-Xptxas -O3 --split-compile=8 --threads 8", ""),
    "maxr232": ("-Xptxas --maxrregcount=232", ""),
    "maxr168": ("-Xptxas --maxrregcount=168", ""),
    "minb2": ("-Xptxas --minnctapersm=2", ""),
    "o2": ("-Xptxas -O2", ""),
    "rul3nl": ("-Xptxas --register-usage-level=3", "-lineinfo"),
}


def one(prob: str, tag: str) -> str:
    flags, drop = VARIANTS[tag]
    cmd = [sys.executable, "h200/spec/newcuda6/np6_sass.py", "build", "--file", FILES[prob],
           "--out", f"{OUT}/{prob}_{tag}.json", "--tag", tag, f"--flags={flags}"]
    if drop:
        cmd += [f"--drop={drop}"]
    log = ROOT / f"{OUT}/{prob}_{tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    log.write_text(p.stdout + p.stderr)
    return f"{'OK  ' if p.returncode == 0 else 'FAIL'} {prob:6s} {tag:8s} {time.time() - t0:5.0f}s{'' if p.returncode == 0 else '  ' + (p.stdout + p.stderr).strip().splitlines()[-1][:120]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par", type=int, default=8)
    ap.add_argument("--only", default="moe,attn,decmo")
    ap.add_argument("--variants", default="")
    a = ap.parse_args()
    probs = [p for p in a.only.split(",") if p]
    tags = [t for t in a.variants.split(",") if t] or list(VARIANTS)
    jobs = [(p, t) for p in probs for t in tags]
    print(f"nvcc {subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout.strip().splitlines()[-1]}")
    print(f"{len(jobs)} builds, par {a.par}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.par) as ex:
        for line in ex.map(lambda j: one(*j), jobs):
            print(line, flush=True)
    print(f"SCREEN DONE {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
