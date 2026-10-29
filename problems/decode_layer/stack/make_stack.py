"""The stacked decode candidate (orchestrator 10-29: ONE candidate whose A/B vs the board file v2bw4 clears 1 % at its CI
low end) = v2bw4 (7e60888d) + O1 (o1b or o1c, whichever wins) + rw (item A) + Grok's TG / FINPF switches, regenerated
from the generators only (no hand edits):
  1. problems/decode_layer/o1_nobarrier/make_o1.py <o1b|o1c>      v2bw4      -> o1_nobarrier/cand_<o1>.py
  2. problems/decode_layer/v2b_t16/make_rw.py <o1b|o1c>           cand_<o1>  -> v2b_t16/cand_rw_<o1>.py      (--no-rw: skip)
  3. problems/decode_layer/tg_port/make_tgport.py [--tg] [--finpf] (Grok, 4cc83714) -> stack/cand_stack_<...>.py
The three edit sets are disjoint (O1 / rw: bf16_proj + glue + _boundary2; TG / FINPF: the TINY MoE build only); checked
10-29: make_tgport's code hunks on cand_rw_o1c are byte-identical to its hunks on v2bw4 (only its provenance line differs).
Every step checks its input md5; this script prints the md5 chain.
usage: python3 problems/decode_layer/stack/make_stack.py <o1b|o1c> [--no-rw | --rw8] [--tg] [--finpf]
"""
import argparse
import hashlib
import pathlib
import subprocess
import sys

LAYER = pathlib.Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("o1", choices=["o1b", "o1c"])
ap.add_argument("--no-rw", action="store_true")
ap.add_argument("--rw8", action="store_true")   # rw only at <= 8 tokens (make_rw.py --t8; 0587: rw REAL LOSS at d16)
ap.add_argument("--tg", action="store_true")
ap.add_argument("--finpf", action="store_true")
a = ap.parse_args()
md5 = lambda p: hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()   # noqa: E731
run = lambda *c: subprocess.run([sys.executable, *map(str, c)], check=True, stdout=subprocess.DEVNULL)   # noqa: E731

print("v2bw4", md5(LAYER / "np2rr_v2b" / "cand_v2bw4.py"))
run(LAYER / "o1_nobarrier" / "make_o1.py", a.o1)
cur = LAYER / "o1_nobarrier" / f"cand_{a.o1}.py"
print(a.o1, md5(cur))
tag = a.o1
if not a.no_rw:
    run(LAYER / "v2b_t16" / "make_rw.py", a.o1, *(["--t8"] if a.rw8 else []))
    rwn = "rw8" if a.rw8 else "rw"
    cur = LAYER / "v2b_t16" / f"cand_{rwn}_{a.o1}.py"
    tag = f"{rwn}_{a.o1}"
    print("rw", md5(cur))
if a.tg or a.finpf:
    suf = ("tg" if a.tg else "") + ("finpf" if a.finpf else "")
    out = LAYER / "stack" / f"cand_stack_{tag}_{suf}.py"
    run(LAYER / "tg_port" / "make_tgport.py", cur, *(["--tg"] if a.tg else []), *(["--finpf"] if a.finpf else []), "-o", out)
    cur = out
    print("tg_port", md5(LAYER / "tg_port" / "make_tgport.py"), "->", md5(cur))
print("STACK", cur.relative_to(LAYER.parent.parent), md5(cur))
