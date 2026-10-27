"""Static PDL-contract check on the sm_90a SASS of the shipped kernels (the invariant of the reviews, csrc/wv9.cu header (a)).

For every kernel that waits on its primary (griddepcontrol.wait = ACQBULK in SASS):
  * every global load BEFORE the wait must be a plain input load (LDG.E / LDG.E.CONSTANT of the gate row, v_scale, seq):
    a load of the primary's output (ws / wsl) is emitted as LDG.E[.64|.128].STRONG.GPU and must come AFTER the wait;
  * report the first STRONG.GPU load's position relative to the wait.
For kernels that do not wait (the main kernels): report that they contain no ACQBULK (they must never be PDL-launched).
Exit status 1 if a STRONG.GPU load precedes an ACQBULK or a main kernel contains ACQBULK.

usage: python pdl_check.py SOURCE.cu [SOURCE.cu ...] [--include DIR] [--workdir DIR] [--main wv9_kernel,dec_kernel,...]
"""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_compare as sc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sources", nargs="+")
ap.add_argument("--include", nargs="*", default=[])
ap.add_argument("--workdir", default="/tmp/pdl_check")
ap.add_argument("--main", default="wv9_kernel", help="comma-separated substrings of kernels that must NOT wait (primary kernels)")
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
text = "\n".join(open(f).read() for f in a.sources)
so = sc.build("pdl", text, ["-O3", "-gencode=arch=compute_90a,code=sm_90a"], a.workdir, a.include)
funcs = sc.dump_sass(so)
dm = sc.demangle(list(funcs))
bad = 0
for k in sorted(funcs, key=lambda k: dm[k]):
    name, ins = dm[k], [x[0] for x in funcs[k]]
    waits = [i for i, t in enumerate(ins) if "ACQBULK" in t]
    is_main = any(m and m in name for m in a.main.split(","))
    loads = [(i, t) for i, t in enumerate(ins) if re.search(r"\bLDG\b|\bLDG\.", t)]
    if is_main:
        status = "OK (no ACQBULK: primary kernel)" if not waits else "BAD: primary kernel contains ACQBULK"
        bad += bool(waits)
        print(f"{status:40s} {name}")
        continue
    if not waits:
        print(f"{'-- (no griddepcontrol.wait)':40s} {name}")
        continue
    w = waits[0]
    pre = [t for i, t in loads if i < w]
    strong_pre = [t for t in pre if "STRONG" in t]
    post_strong = [t for i, t in loads if i > w and "STRONG" in t]
    status = "OK" if not strong_pre and post_strong else "BAD"
    bad += status == "BAD"
    kinds = sorted({re.sub(r"\s.*", "", t.split("LDG", 1)[1]) if "LDG" in t else t for t in pre})
    print(f"{status:40s} {name}\n    before wait: {len(pre)} global loads (kinds LDG{', LDG'.join(kinds) if kinds else ' none'}), "
          f"{len(strong_pre)} STRONG.GPU;  after wait: {len(post_strong)} STRONG.GPU loads")
sys.exit(1 if bad else 0)
