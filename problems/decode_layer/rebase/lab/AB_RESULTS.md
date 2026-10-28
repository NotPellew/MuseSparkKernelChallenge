# Noise-aware A/B of the next-round extras (dev box, `dev/tools/abstat.py`), 2026-10-28 00:39–00:45 UTC

Lab only: the frozen candidate `cand_vj_np1_frozen.py` (eb7250df), the base, h1a/h1b and make_h1.py were only read.
Protocol (dev/kb/infra.md "A/B protocol"): H200 dev box okc-h200p (judge image); 6 independent blocks per arm, each a
fresh process with a fresh prepare of both variants, prepare order and first-replayed side alternating (AB/BA);
40 interleaved cold-L2 graph-replay pairs per scored shape per block; A/A control = the frozen file vs a separately
built copy of itself (`v_aa.py`, renamed CUDA extensions), same 6-block schedule, blocks of the three arms interleaved
in time (jobs 0090–0107). Weights 46 (sliding) / 16 (full). Every replay of every block passed reference.check.

Files: `make_lab.py` (variants from the frozen file), `ab_block.py` (one block), `merge_ab.py`, `results/out_{aa,nnun,v18}/`,
`results/ab_{nnun,v18}.json` (abstat input), `results/verdict_{nnun,v18}.json`.

## Verdicts (B/A < 1: B faster; A = frozen)

| arm | change | abstat geomean B/A [95% CI] | A/A band | verdict |
|---|---|---|---|---|
| **v18** | bf16 hybrid's v18 kernels (MIT) for qkv / o / unpooler at T 65..256 (buckets 128, 256) | **0.9931 [0.9921, 0.9941]** | ±0.17% | **REAL WIN (−0.69%)** |
| nnun | transposed BF16 unpooler copy (cuBLAS NN) at T 33..128 | 0.9998 [0.9991, 1.0005] | ±0.17% | NOISE |

Per shape, against the per-shape A/A ratio (difference of log ratios, t-interval over 6 + 6 blocks):

| shape | A/A | v18 | v18 − A/A | nnun | nnun − A/A |
|---|---|---|---|---|---|
| decode 1 sliding | 1.0052 | 1.0041 | −0.11% noise | 1.0005 | −0.47% noise |
| decode 1 full | 1.0086 | 1.0035 | −0.51% | 1.0038 | −0.48% |
| decode 16 sliding | 0.9995 | 0.9980 | −0.15% noise | 1.0022 | +0.27% noise |
| decode 16 full | 1.0029 | 1.0018 | −0.11% noise | 1.0033 | +0.04% noise |
| decode 32 sliding | 0.9980 | 1.0013 | +0.33% (marginal) | 0.9996 | +0.16% noise |
| decode 32 full | 0.9992 | 0.9994 | +0.02% noise | 0.9997 | +0.05% noise |
| verify 1 sliding | 1.0007 | 1.0037 | +0.30% noise | 0.9992 | −0.16% noise |
| verify 1 full | 1.0041 | 1.0016 | −0.25% noise | 1.0084 | +0.43% noise |
| **verify 16 sliding** | 0.9996 | **0.9726** | **−2.74% WIN** | 0.9955 | −0.42% WIN |
| **verify 16 full** | 0.9972 | **0.9777** | **−1.97% WIN** | 0.9945 | −0.28% WIN |
| **verify 32 sliding** | 0.9988 | **0.9762** | **−2.30% WIN** | 0.9977 | −0.12% noise |
| **verify 32 full** | 1.0013 | **0.9838** | **−1.76% WIN** | 1.0014 | +0.01% noise |

- v18 touches only T > 32 (the four verify-16/32 shapes); there it saves 7–8 µs per shape (qkv `qb_kernel` at 128, a
  pinned cuBLASLt tile at 256, o `ol_projection` / `rl_early_projection`, unpooler pinned cuBLASLt NN). The shapes with
  T ≤ 32 run byte-identical code in A and B; their residuals (−0.5 … +0.33%) are the per-shape A/A spread (the A/A
  itself shows up to +0.86% on decode 1 full), so the one marginal flag (decode 32 sliding +0.33%) is not a code-path
  regression. abstat's own per-shape flag (decode 16 full 1.0018 vs the global ±0.17% band) is likewise inside the
  per-shape A/A spread (A/A 1.0029 there).
- nnun: real but tiny at T128 (−0.3…−0.4%), NOISE overall; and v18 would replace the unpooler at T128 anyway → drop.

## v18 port: what it costs (for the next round)

- Prepare: v18's own prepare is ~66 s cold on the judge (r13 hybrid checks: "ours 104, v18 66"); here 1.3–20 s warm.
  Frozen 94.9 s + ~66 s ≈ 160 s judge prepare, well under 300 s; admit it behind a deadline like B3 (skip v18 if late).
- Code: the 7,193-line v18 module (zlib/base64 in dev/r13_hybrid/cand_r13_hybrid_frozen.py), MIT (Copyright (c) 2026
  Nathen Fernandes, NathenFernandes/muse-bf16-proj @ 86aff75e): carry the MIT notice. Only three custom kernels are on
  the adopted path (qb_kernel, ol_projection, rl_early_projection); the rest are cuBLASLt calls.
- Lab validation of the v18 variant (`v_v18.py`, dev box): gate 0110 **GATE ALL OK** (13 tests + 12 scored + 7 nearby
  + 15 extra, eager + graph; nearby T 33–64 / 65–256 / > 256 exercise both buckets and the cuBLAS paths); soak 0111
  **SOAK ALL OK** (15 shapes × 1000 queued replays + interleaved, guards OK).
- NOT done: sanitizers of v18's three kernels. 0112/0113 ran v18's whole prepare under compute-sanitizer (> 10 min,
  blocking other lanes) and were cancelled. Next round: a driver that builds only v18's qkv / olayer / cuBLASLt
  sub-modules, then synccheck / memcheck / racecheck; plus the same static audit as h1 (consumer WAR proxy fence before
  each TMA-slot release, in-grid waits → cooperative launch) of qb_kernel, ol_projection, rl_early_projection.
- Port shape: embed v18 with its MIT notice, build it in prepare behind a deadline (B3-style, skip if late), numerics
  check per (layer, bucket) as in `v_v18.py`, use it for qkv / o / unpooler at T 65..256 only; then the block A/B again
  on the port itself (≥ 3 blocks + A/A) and one exact-file judge check.

## The port itself: np2 vs np1b (2026-10-28 ~02:00 UTC, jobs 0164–0175)

`cand_vj_np2.py` (4631f9f0) vs `cand_vj_np1b.py` (5e530be3), 6 blocks + A/A (`v_aa_np1b.py`), same protocol:
**REAL WIN 0.9924 [0.9913, 0.9934]**, A/A ±0.22%; verify 16/32 −1.7…−3.1% vs the per-shape A/A (`pershape_aa.py`),
T ≤ 32 shapes noise vs A/A. Results `results/out_np2`, `results/out_aa4`, `results/ab_np2.json`, `results/verdict_np2.json`.
Judge `92b0adf806cb471f` 2.0845×. Details: ../NOTES_np1b_np2.md "np2 evidence".

## np2b (plain trimmed v18) vs np2 (2026-10-28 ~05:45 UTC, jobs 0218–0229)

Same protocol, A = np2, B = np2b, A/A = np2 vs `v_aa_np2.py`: **NOISE 1.0007 [0.9997, 1.0016]**, A/A ±0.19%; per shape
vs A/A noise on 11 / 12 (verify 16 full −0.32%, chance: identical kernels). `results/out_np2b`, `results/out_aa5`,
`results/ab_np2b.json`, `results/verdict_np2b.json`. Judge `11b90b2da50a42df` 2.0987×.
