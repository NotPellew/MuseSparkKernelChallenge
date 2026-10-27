"""The per-batch-size dispatch table: which kernel pair, how many CTAs per SM, which dataflow, for a given token count.

Pure python, no torch, CPU-testable (tests/test_dispatch_vs_board.py compares it with the board file's `_pick` / DEFAULTS).

Measured basis (judge H200; per-bucket numbers in README section 4 and problems/moe_w4a16/NOTES.md; "paired" = in-prepare A/B of the candidate against the
previous table entry, graph replays, cold L2, 7 routings x 3 rounds x 2 orders):
  * tile width / k-slice split / CTAs per SM were swept per bucket on the judge (C3 sweep, rounds 2-9) and frozen (the r15_f1 board table);
  * DFL (dataflow) replaced plain PDL at buckets >= 4 in rounds 10-11 (r15_f1 -> r17_fe -> r18_fb); the flush window FL is 2 up to bs 64 and 3 from bs 65 (r17 labs;
    FL1 loses, FL3 = FL2 at bs 16 / 32);
  * adaptive 16-token tiles ("a2") at bs 23-181 and the dequant-once 32-token K1 ("a4", 1 CTA/SM) from bs 182 (rounds 10-11);
  * bs 1-2 keep the plain-PDL pair of the r15_f1 board.
Sizes between the measured ones (bs 1, 4, 8, 16, 32, 128, 256 and the lab sizes listed in the README) take the nearest bucket in log space: an interpolation, not a measured crossover.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

BS_CHUNK = 1024          # larger batches run as independent chunks of at most 1024 tokens
BUCKETS = (1, 4, 8, 16, 32, 128, 256, 512, 1024)


@dataclass(frozen=True)
class Entry:
    k1: str      # K1 variant (csrc/moe_w4a16_ext.cu VARIANTS)
    k2: str      # K2 variant
    ctas1: int   # CTAs per SM requested for K1's grid (capped by the occupancy of the variant at this bs)
    ctas2: int
    dfl: int     # 0: plain PDL (K2 executes griddepcontrol.wait); n > 0: DFL dataflow with lazy-flush window FL = n


# bucket -> entry. "a2": adaptive tiles up to 16 tokens (an expert with > 8 tokens runs ONE 16-token tile, so its weights are
# dequantised once per 16 tokens); "a4": adaptive up to 32 tokens (the dequant-once K1, 1 CTA/SM, 221 registers).
TABLE = {
    1:    Entry("k1_ks8_rb2_nt1",     "k2_ks4_rb1_nt1",     2, 3, 0),
    4:    Entry("k1_ks4_rb2_nt1_dfl", "k2_ks4_rb2_nt1_dfl", 2, 2, 2),
    8:    Entry("k1_ks2_rb2_nt1_dfl", "k2_ks4_rb2_nt1_dfl", 2, 2, 2),
    16:   Entry("k1_ks4_rb2_nt1_dfl", "k2_ks2_rb2_nt1_dfl", 2, 2, 2),
    32:   Entry("k1_ks2_rb2_a2_dfl",  "k2_ks2_rb2_a2_dfl",  2, 2, 2),
    128:  Entry("k1_ks2_rb2_a2_dfl",  "k2_ks2_rb2_a2_dfl",  2, 2, 3),
    256:  Entry("k1_ks2_rb2_a4_dfl",  "k2_ks2_rb2_nt2_dfl", 1, 2, 3),
    512:  Entry("k1_ks2_rb2_a4_dfl",  "k2_ks2_rb2_nt2_dfl", 1, 2, 3),
    1024: Entry("k1_ks2_rb2_a4_dfl",  "k2_ks2_rb2_nt2_dfl", 1, 2, 3),
}
# Fits any shared-memory size (x in registers, no DFL); used when a table entry does not fit the device at this bs.
PORTABLE = Entry("k1_portable", "k2_portable", 3, 3, 0)
# Any E4M3 block-scale byte (shared-memory LUT); used for the whole bank when the repack finds a scale outside the fast path.
GENSCALE = ("k1_genscale", "k2_genscale")

# bs -> bucket: the log-nearest bucket, ties to the smaller. Written out (upper bound of each bucket) so it can be read at a glance:
#   bs 1-2 -> 1, 3-5 -> 4, 6-11 -> 8, 12-22 -> 16, 23-64 -> 32, 65-181 -> 128, 182-362 -> 256, 363-724 -> 512, >= 725 -> 1024
_UPPER = ((2, 1), (5, 4), (11, 8), (22, 16), (64, 32), (181, 128), (362, 256), (724, 512))


def bucket_of(bs: int) -> int:
    for hi, bucket in _UPPER:
        if bs <= hi:
            return bucket
    return 1024


def bucket_of_log(bs: int) -> int:
    """The definition the table was tuned with (the board file's _pick): nearest bucket in log space, ties to the smaller."""
    return min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))


def choose(bs: int, *, smem_ok=lambda variant, bs: True, scales_fast: bool = True) -> Entry:
    """The plan for a chunk of `bs` <= 1024 tokens.
    smem_ok(variant_name, bs): does the variant's dynamic shared memory fit the device (H100/H200: always)?
    scales_fast: the repack found only zero / positive-normal E4M3 block scales (else the generic-scale pair runs)."""
    e = TABLE[bucket_of(bs)]
    if not scales_fast:
        e = Entry(GENSCALE[0], GENSCALE[1], e.ctas1, e.ctas2, 0)   # DFL kernels are not instantiated with the LUT
    if not (smem_ok(e.k1, bs) and smem_ok(e.k2, bs)):
        e = PORTABLE
    return e
