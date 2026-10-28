#!/usr/bin/env python3
"""Lab: elect.sync at prefill hard1's single-thread TMA issue and barrier-arm sites.

Does not edit cand_vj_hard1.py. Not a submit file. Not an exact check.
hard1 stays the freeze. A is hard1, B is this copy, so the A/B is only elect.sync.

The sm_90 issuers are one thread of a producer warp (thread 0, or MOE_PB, which is
0 or 256). np_elected() runs on every lane of that warp. A full warp elects lane 0.
The elect asm has no memory clobber (see h5_elect.py). mbarrier.inval, the non-sm_90
cp.async path, and the publisher's lane-0 atomic (shuffled from lane 0) stay.

usage: python3 problems/prefill_layer/rebase/lab/h1_elect.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HARD1 = ROOT / "problems" / "prefill_layer" / "rebase" / "cand_vj_hard1.py"
OUT = ROOT / "problems" / "prefill_layer" / "rebase" / "lab" / "h1elect" / "elect.py"
EXPECT_MD5 = "56236d80a81850936abf15f13f369334"

# The helper must sit outside the __CUDA_ARCH__ >= 900 block. bulk_g2s lives inside
# that block, and a macro defined there is invisible to the host parse of later
# call sites (nvcc: identifier "NP_W0_ELECT" is undefined).
HELPER = """// One lane of this warp. Lane 0 when every lane is active. Call from every lane of that warp only.
DEVI int np_elected() {
  unsigned r;
  asm volatile("{ .reg .b32 l; .reg .pred p; elect.sync l|p, 0xffffffff; selp.b32 %0, 1, 0, p; }" : "=r"(r));
  return (int)r;
}
#define NP_W0_ELECT() (((threadIdx.x) >> 5) == 0 && np_elected())
"""

ANCHOR = """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
"""

REPLACEMENTS = [
    (
        "      if (threadIdx.x == 0) {\n        for (int s = 0; s < nst; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n          mbar_init(bars + 8 * s, 1);\n",
        "      if (NP_W0_ELECT()) {\n        for (int s = 0; s < nst; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n          mbar_init(bars + 8 * s, 1);\n",
        1,
    ),
    (
        "      if (threadIdx.x == 0) {\n        for (int ks = 0; ks < KS; ++ks) {\n",
        "      if (NP_W0_ELECT()) {\n        for (int ks = 0; ks < KS; ++ks) {\n",
        1,
    ),
    (
        "  if (threadIdx.x == 0) {\n    for (int s = 0; s < NSLOT; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      mbar_init(bars + 8 * s, 1);\n",
        "  if (NP_W0_ELECT()) {\n    for (int s = 0; s < NSLOT; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      mbar_init(bars + 8 * s, 1);\n",
        1,
    ),
    (
        "    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\");\n    if (threadIdx.x == 0) {\n      int k = 0;\n",
        "    asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\");\n    if (NP_W0_ELECT()) {\n      int k = 0;\n",
        1,
    ),
    (
        "  if (threadIdx.x == 0) {\n    *reinterpret_cast<volatile int*>(base + 240) = 0;\n",
        "  if (NP_W0_ELECT()) {\n    *reinterpret_cast<volatile int*>(base + 240) = 0;\n",
        1,
    ),
    (
        "    if (threadIdx.x == MOE_PB) {\n",
        "    if (threadIdx.x >= MOE_PB && threadIdx.x < MOE_PB + 32 && np_elected()) {\n",
        1,
    ),
    (
        "          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy\n            if (lane == 0) {\n              bulk_s2g(dst, stg_s, amount);\n",
        "          if (kind == 0) {  // one contiguous tile-layout block: a single bulk copy\n            if (np_elected()) {\n              bulk_s2g(dst, stg_s, amount);\n",
        1,
    ),
    (
        "  if (threadIdx.x == 0) {\n    for (int s = 0; s < ASTAGES; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      mbar_init(bars + 8 * s, 1);\n",
        "  if (NP_W0_ELECT()) {\n    for (int s = 0; s < ASTAGES; ++s) {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n      mbar_init(bars + 8 * s, 1);\n",
        1,
    ),
    (
        "    if (ptid == 0) {\n",
        "    if (NP_W0_ELECT()) {\n",
        1,
    ),
    (
        "  if (threadIdx.x == 0) {\n    for (int s = 0; s < ASTAGES; ++s) {\n      mbar_init(bars + 8 * s, 1);\n",
        "  if (NP_W0_ELECT()) {\n    for (int s = 0; s < ASTAGES; ++s) {\n      mbar_init(bars + 8 * s, 1);\n",
        1,
    ),
    (
        "    else asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\");\n    if (threadIdx.x == 0) {\n      int s = 0;\n",
        "    else asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\");\n    if (NP_W0_ELECT()) {\n      int s = 0;\n",
        1,
    ),
]


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    src = HARD1.read_text(encoding="utf-8")
    digest = hashlib.md5(src.encode()).hexdigest()
    if digest != EXPECT_MD5:
        raise SystemExit(f"hard1 md5 {digest} != {EXPECT_MD5}; refuse to transform a changed file")
    if not src.startswith("# okc: problem=muse_prefill_layer\n"):
        raise SystemExit("hard1 header missing")
    text = once(src, ANCHOR, HELPER + ANCHOR, "elect helper")
    define_at = text.find("#define NP_W0_ELECT()")
    guard_at = text.find(ANCHOR)
    if define_at < 0 or guard_at < 0 or define_at > guard_at:
        raise SystemExit("NP_W0_ELECT define is not before the sm_90 block")
    for old, new, nexpect in REPLACEMENTS:
        n = text.count(old)
        if n != nexpect:
            raise SystemExit(f"count {n} != {nexpect} for {old.splitlines()[0]!r}")
        text = text.replace(old, new)
    note = (
        "# LAB elect.sync. Not a submit file. Copied from cand_vj_hard1.py. Do not exact-check.\n"
        "# hard1 stays the freeze. Single-thread TMA issue and mbarrier init go through the elect helper.\n"
    )
    text = once(text, "# okc: problem=muse_prefill_layer\n", "# okc: problem=muse_prefill_layer\n" + note, "banner")
    if text.count("elect.sync l|p") != 1:
        raise SystemExit(f"elect.sync opcode count {text.count('elect.sync l|p')}")
    calls = text.count("np_elected()")
    w0 = text.count("NP_W0_ELECT()")
    # def + macro body + MOE_PB issuer + publisher bulk_s2g. Nine NP_W0_ELECT sites plus the define.
    if calls != 4 or w0 != 10:
        raise SystemExit(f"np_elected() {calls} NP_W0_ELECT() {w0}")
    if "fence.proxy.async.shared::cta;" not in text:
        raise SystemExit("hard1 fence missing")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"WROTE {OUT} bytes {OUT.stat().st_size} md5 {hashlib.md5(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
