# BF16 whole-problem leverage ledger (source/data v1)

2026-11-01. Owner: DeepSeek Go MAX (analysis only). Directory:
`dev/research/problem_owners_2026-10-31/bf16/whole_problem_leverage_v1/`
(seal `f283bbc404430dbec80434c10a65993c22129d016353569cef94b0db2f1824cd`, 16
payload files). Read `REPORT.md` there; `TABLES.md` is the generated appendix;
`TESTS.txt` is the 29-check receipt.

## What this is

A bounded, reproducible, stdlib-only ledger of **where whole-problem BF16 time and
leverage live**, derived from the pinned historical exact-file BOARD receipt
`9217ec59230544c6` (`r13hybrid`, judge 1.5011, 9/9) plus the completed I1/pooler/I4/
descriptor32/prepare audits. No kernel, no candidate, no GPU, no timing, no READY.
BF16 whole-problem goal remains **NOT_PROVEN**.

## Findings worth keeping

1. **The score is a geometric mean over six equal-weight loads**, and the recorded
   `1.501086146809363` reproduces bit-for-bit from `Σ(62 × shape time)` per load.
   Therefore:
   * a uniform **5.7955%** reduction of **one whole load** = +1% problem;
   * a single shape needs `(1 − 1.01^-6) / share`, which is brutal for small shares.
2. **Zero-cost ceilings (cell time → 0):** I1 `o@decode 1` **2.6277%**,
   I2 `o@verify 1` **2.6029%**, I4 `pooler@verify 16` **6.3775%**;
   I3 (prepare) and I0 (census) **0** — neither touches a timed cell.
3. **Required single-cell reduction for +1%:** I1 40.21% (1.6726×), I2 40.56%
   (1.6824×), I4 18.70% (1.2300×). Only **12 of 30** cells can reach +1% alone even
   if they hit the judge's own nominal floor; every `o` cell is excluded.
4. **Breadth beats depth.** Uniform reduction needed for +1%: pooler **3.04%**,
   qkv_gate 4.30%, unpooler 4.33%, o 8.35%, router 10.19%; pooler+unpooler
   together **1.79%**. Same relative work across a layer family is worth ~6× a
   single cell's factor.
5. **I4's measured isolated 4.1443%** (one bank, staging-free, not BOARD, not whole
   problem) transfers to **+0.20704%** whole-problem. The successor's mandatory
   2 MiB per-call staging leaves **+0.09593%** (nominal bandwidth) or **+0.05145%**
   (the cell's own 3.4224 TB/s effective bandwidth). It needs 4.51× that measured
   4.14% cell gain to matter.
6. **I4 is not a byte win.** Logical ledger 70,516,736 B vs 70,254,592 B raw
   (+262,144 B): 16 MiB of saved payload is offset by 16 MiB of FP32 partial
   write+read. With staging: 72,613,888 B (+3.36%). Its 4.14% is latency, not bytes.
7. **`score_us` is not reproducible** from the two per-shape fields: recomputed
   geomean of our load times is 3188.5362 vs reported 3218.2030 (**0.9304%**).
   The speedup field is exact. Aggregation detail UNKNOWN; leverage is
   share-based and a test proves it is invariant to that scale.
8. **I3 has zero timed leverage.** The natural full prepare measured 303.664800763 s
   vs the unchanged 300 s admission, with 27 presets skipped at the 260 s screen and
   `ours 156 s + v18 107 s` already ≥ 262 s. Pruning cannot by itself be a kernel
   gain; it gates whether any route-specific cell exists.
9. **Absent datum that decides the next fork (source-corrected).** The v2 packer
   and consumer are bound to the pooler tensor `(4096, 8192)`:
   `_i4_weight_metadata` rejects the unpooler's `(8192, 4096)`, the packer's 32
   tiles × 128 rows give N = 4096, `reshape(8, 16, 128, 64)` gives K = 8192, escape
   groups are 4 ranks × 8 warps per tile capped at 64 (`kb % 32` in the descriptor,
   `kb // 32` as the group index), and `_i4_eligible` admits exactly
   `(pooler, m=128)`. The **format** is m-independent; the **consumer** is m=128
   only; m 1/8/16/32 are served by the v18 hybrid arm (zlib-embedded source), 256 by
   a transposed cuBLAS(Lt) copy, and the raw tensor plus the `_lsk_pack` permutation
   are retained. So
   the open question is whether one plane + one decode can serve all six scored m
   and replace the lsk permutation and the transposed copy (one live layout). If
   yes, the 3.04% (or 1.79%) breadth target is the cheap path. If no, I4 stays an
   m=128 route at +0.207% staging-free and +0.096%..+0.051% staged, which needs
   4.51× the measured 4.14% cell gain and is far below the band.

## Do not retry / do not repeat

* Do **not** convert a narrow single-cell ratio into a whole-problem gain. Use
  `r = (1 − 1.01^-6)/share` and the geometric-mean transfer. A 4% cell gain on a
  10–15% share is ~0.1%, not 4%.
* Do **not** present `median_raw_ns`/`event_median_ns` (gross graph times) as the
  score basis, and do not mix profile "GPU time" with judge-effective times. A gross
  basis gives 1.0634 for this receipt, which is not the recorded 1.5011.
* Do **not** treat the descriptor32 v2 timing as a BOARD gain (it is a policy effect
  vs `fixed32`), nor the I4 restricted 1.0657 four-escape diagnostic as a production
  number.
* Do **not** quote I4's 48 MiB payload as a byte saving without the 16 MiB partial
  IO and the 2 MiB staging.
* Do **not** multiply `62,259,200 B` by 60 and call it a serving budget.
* Do **not** re-read `prepared_v1/`, the quarantined cache or the DO_NOT_READ
  ledgers for this question; the needed numbers are pinned in the artifacts.

## REVISIT

* With the pooler access-pattern answer from the pinned candidate (can one
  lossless plane + one decode serve m 1/8/16/32/128/256, replacing the lsk
  permutation and the transposed copy) — this decides 3.04%/1.79% breadth versus
  the 18.70% single-cell requirement.
* With any real current-BOARD resolved-consumer receipt (I0): then re-run this
  ledger against the actual selected routes instead of the historical symbols.
* With a measured single-cell factor on a cell whose required reduction is ≤ its
  own byte-ledger headroom (the 12-cell list in `TABLES.md`).
* Not with a new hardware campaign, not with a forced adoption, not with a
  prepare-cap change, not with a re-roll.

## Action counts

native/compiler/GPU/remote/queue/okc/git/child actions: **0**. Files written
outside the two owned paths: **0**. Inputs modified: **0**.
