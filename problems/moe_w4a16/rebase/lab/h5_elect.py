#!/usr/bin/env python3
"""Lab: elect.sync at MoE hard5's single-thread TMA issue and barrier-arm sites.

Does not edit cand_vj_hard5.py. Not a submit file. Not an exact check.

Job 0306 (MEASURED, H200): elect.sync vs if (lane == 0) was a REAL WIN of 1.63% on an
issue-dominated ring. On a full warp the elected lane is lane 0, so the issuer thread
does not change. np_elected() is a warp collective: every lane of that warp must call
it, and no other warp may. The elect asm has no memory clobber. The cp.async.bulk it
guards already has one. Job 0283 measured an extra empty memory clobber as a 5.2% loss
on the full prefill file, so this lab does not copy the probe's ::: "memory".

Left unchanged: spin polls, consumer mbar_arrive releases, K1, K6, K7, the read fence,
the cp.async x fence, and the bandwidth-probe kernels (bw::tma_kernel is not kernel_fn).

usage: python3 problems/moe_w4a16/rebase/lab/h5_elect.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HARD5 = ROOT / "problems" / "moe_w4a16" / "rebase" / "cand_vj_hard5.py"
OUT = ROOT / "problems" / "moe_w4a16" / "rebase" / "lab" / "h5elect" / "elect.py"
EXPECT_MD5 = "b5569bc70a0da5ef1d3fef82457d7996"

HELPER = """__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// One lane of this warp. Lane 0 when every lane is active. Call from every lane of that warp only.
__device__ __forceinline__ int np_elected() {
  unsigned r;
  asm volatile("{ .reg .b32 l; .reg .pred p; elect.sync l|p, 0xffffffff; selp.b32 %0, 1, 0, p; }" : "=r"(r));
  return (int)r;
}
#define NP_W0_ELECT() (((threadIdx.x) >> 5) == 0 && np_elected())
"""

OLD_SMEM = """__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
"""

# (old, new, expected count). Each elect site is a warp-uniform guard.
REPLACEMENTS = [
    (
        "  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);\n",
        "  if (NP_W0_ELECT()) ring_issue<PB>(p, S, v, slot, bar);\n",
        1,
    ),
    (
        """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
""",
        """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (NP_W0_ELECT()) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
""",
        1,
    ),
    (
        "  if ((threadIdx.x & 31) != 0) return;\n",
        "  if (!np_elected()) return;\n",
        2,
    ),
    (
        """  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
""",
        """  if (np_elected())
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
""",
        1,
    ),
    (
        "    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it\n",
        "    if (!OKC_WSRF && !OKC_WSB && np_elected() && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it\n",
        1,
    ),
    (
        "    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n",
        "    if (NP_W0_ELECT()) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n",
        1,
    ),
    (
        "    if (warp == 0 && lane == 0) {  // refill this slot as soon as every compute warp released it (not the helper)\n",
        "    if (warp == 0 && np_elected()) {  // refill this slot as soon as every compute warp released it (not the helper)\n",
        1,
    ),
    (
        "    if (ln == 0) {\n",
        "    if (np_elected()) {\n",
        2,
    ),
    (
        "  if (tid == 0) {\n#if !FAST1_ON\n",
        "  if (NP_W0_ELECT()) {\n#if !FAST1_ON\n",
        1,
    ),
]


def once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    src = HARD5.read_text(encoding="utf-8")
    digest = hashlib.md5(src.encode()).hexdigest()
    if digest != EXPECT_MD5:
        raise SystemExit(f"hard5 md5 {digest} != {EXPECT_MD5}; refuse to transform a changed file")
    if not src.startswith("# okc: problem=muse_moe_w4a16\n"):
        raise SystemExit("hard5 header missing")
    text = once(src, OLD_SMEM, HELPER, "smem_u32")
    for old, new, nexpect in REPLACEMENTS:
        n = text.count(old)
        if n != nexpect:
            raise SystemExit(f"count {n} != {nexpect} for {old.splitlines()[0]!r}")
        text = text.replace(old, new)
    text = once(
        text,
        "name=f\"okc_moe_w4a16_v216h5_{tag}_sm{arch}\"",
        "name=f\"okc_moe_w4a16_v216h5el_{tag}_sm{arch}\"",
        "extension",
    )
    note = (
        "# LAB elect.sync. Not a submit file. Copied from cand_vj_hard5.py. Do not exact-check.\n"
        "# Single-thread TMA issue and mbarrier init go through the elect helper.\n"
        "# K1, K6, K7, the read fence, and the cp.async x fence are unchanged.\n"
    )
    text = once(text, "# okc: problem=muse_moe_w4a16\n", "# okc: problem=muse_moe_w4a16\n" + note, "banner")
    if text.count("elect.sync l|p") != 1:
        raise SystemExit(f"elect.sync opcode count {text.count('elect.sync l|p')}")
    # def + macro body + 7 calls (2 producer returns, helper prologue, helper refill, WSRF, 2 FAST1)
    if text.count("np_elected()") != 9:
        raise SystemExit(f"np_elected() count {text.count('np_elected()')}")
    # macro definition plus ring_issue_all, fat_issue, WSB refill, main mbarrier init
    if text.count("NP_W0_ELECT()") != 5:
        raise SystemExit(f"NP_W0_ELECT() count {text.count('NP_W0_ELECT()')}")
    if 'asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")' not in text:
        raise SystemExit("K1 asm missing")
    if text.count("NP_GLOBAL_PROXY_FENCE();") != 4:
        raise SystemExit("K6 call count changed")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"WROTE {OUT} bytes {OUT.stat().st_size} md5 {hashlib.md5(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
