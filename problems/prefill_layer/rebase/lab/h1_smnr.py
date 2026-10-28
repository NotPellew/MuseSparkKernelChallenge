#!/usr/bin/env python3
"""Lab: prefill hard1 with setmaxnreg removed from attn_fwd_sk only.

hard1 already has __launch_bounds__(128*(NWG+1), 1) and
setmaxnreg.dec 24/40 plus inc 160/232 in attn_fwd_sk. The 13.0 spill
(48 B frame, 56 B spill stores) was measured on that kernel. This copy
deletes those four instructions so the A/B is the existing split, not a
second copy of it. MoE and the non-stream-K attention kernel keep theirs.

A = cand_vj_hard1.py (setmaxnreg present). B = this file (removed).
Ratio B/A > 1 means removing it slowed the graph.

Does not edit hard1. Not a submit file. Not an exact check.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HARD1 = ROOT / "problems" / "prefill_layer" / "rebase" / "cand_vj_hard1.py"
OUT = ROOT / "problems" / "prefill_layer" / "rebase" / "lab" / "h1smnr" / "nosmnr.py"
EXPECT_MD5 = "56236d80a81850936abf15f13f369334"

DEC = """    if constexpr (NWG >= 3) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");
    if (threadIdx.x == 0) {
      int s = 0;
"""
DEC_NEW = """    // LAB: attn_fwd_sk setmaxnreg.dec removed. Launch bounds stay.
    if (threadIdx.x == 0) {
      int s = 0;
"""
INC = """  if constexpr (NWG == 3) asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");
  const int ctid = threadIdx.x - 128;
"""
INC_NEW = """  // LAB: attn_fwd_sk setmaxnreg.inc removed.
  const int ctid = threadIdx.x - 128;
"""


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    src = HARD1.read_text(encoding="utf-8")
    digest = hashlib.md5(src.encode()).hexdigest()
    if digest != EXPECT_MD5:
        raise SystemExit(f"hard1 md5 {digest} != {EXPECT_MD5}")
    text = once(src, DEC, DEC_NEW, "dec")
    text = once(text, INC, INC_NEW, "inc")
    note = (
        "# LAB: attn_fwd_sk setmaxnreg removed. Not a submit file. Do not exact-check.\n"
        "# Other kernels keep setmaxnreg. hard1 stays the freeze.\n"
    )
    text = once(text, "# okc: problem=muse_prefill_layer\n", "# okc: problem=muse_prefill_layer\n" + note, "banner")
    if text.count("setmaxnreg") < 4:
        raise SystemExit("other setmaxnreg sites disappeared")
    if "attn_fwd_sk setmaxnreg.dec removed" not in text:
        raise SystemExit("dec comment missing")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"WROTE {OUT} md5 {hashlib.md5(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
