# GROKBOT answer 2026-10-28f: A/B layout anomaly (ASK_GROKBOT_ab_layout_anomaly.md)

Sources are code and data only: `problems/decode_layer/moegap/run_ab.sh`, `rebase/lab/ab_block.py`, `dev/tools/abstat.py`, and
`moegap/results/{,np2c_targeted/,np2b_targeted/}{aa,ab}/block_1..6.json`. Scripts (CPU only):
`dev/research/ab_layout_perblock_2026-10-28.py <dirs…>` writes /tmp/kl_ab_perblock.json, then
`dev/research/ab_aa_corrected_2026-10-28.py` reads it.
Labels: MEASURED means computed by me from the block JSONs. CLAIMED means taken from a file or handoff. ESTIMATED means inference. UNVERIFIABLE means not checkable here.

## Bottom line
The per-shape "REAL LOSS" flags in np2c_targeted (0428) are **not real**. They are the per-shape A/A offset of the harness, and the A/A run shows the same offset at the same shapes:

| shape | AA (B/A) | AB (B/A) |
|---|---|---|
| b1 full | 1.0091 | 1.0073 |
| b1 full q8 | 1.0067 | 1.0098 |
| b1 sl q8 | 1.0047 | 1.0061 |
| b16 full | 1.0013 | 1.0035 |

After dividing out the per-shape A/A ratio and testing AB vs AA block medians (Welch, Holm over 12 shapes), **no shape in np2c_targeted is significant**, in either direction. The b32 sliding "REAL WIN" also shrinks: 0.9933 becomes 0.9957, p = 0.085 (MEASURED).

The bug is in the gate, not the kernels. `abstat.py` compares every per-shape ratio against ONE aggregate band (`aa_band`, ±0.34 %; lines 152–156 and 189). The per-shape A/A offsets are up to +0.91 %, so they exceed that band and get flagged.

## 1. Asymmetries in the decode A/B harness (code)
Decode does NOT use `dev/tools/vj_ab.py`, which only handles moe/attn/prefill, so the orchestrator's lead about prepare order at vj_ab.py:167/241 does not apply. Decode uses `run_ab.sh` → `rebase/lab/ab_block.py`.

| # | Item | Status |
|---|---|---|
| a | Prepare order **alternates** with the block order: `for side in order`, ab_block.py:48. MEASURED from `_meta.prepare_s` in all 36 blocks: whichever side is prepared first takes 8.8–9.6 s, the second takes 0.71–0.89 s (warm caches). | Symmetric |
| b | Timing order inside a rep alternates per rep and per block (lines 88–90). | Symmetric |
| c | **Per-shape input clone and graph capture are always A then B**: `for side in ("A","B")`, line 81. A's inputs, KV/out buffers and graph-pool allocations always come first and B's second, in every block and every run. | **Fixed asymmetry** |
| d | Each side gets its own weight clone at prepare time (line 51). Their addresses alternate with (a). | Symmetric over blocks |
| e | AA copy vs real candidate. `v_aa_np2c.py` renames all 3 `load_inline` names (`np2caa_*`), so it loads its own .so. `cand_moegap_targeted.py` keeps the `np2c_*` names for att7, bf16proj and the main MoE, so in the AB process B **shares A's loaded extension and its C++ statics**. Only `_moe_low` is new (`np2mgw_*`). | AA ≠ AB difference, but the offset is present in AA, so this is not its cause |
| f | `run_ab.sh` runs the AA block i right before the AB block i, with the same order. | Run-order confound, small |

## 2. Lead tests (MEASURED; 3 independent jobs: 0417 wgsbalance, 0428 np2c_targeted, np2b_targeted)

A/A per-shape geomean of block-median B/A:

| shape | 0417 | 0428 | np2b_t | AB-order blocks (0417/0428/np2b) | BA-order blocks |
|---|---|---|---|---|---|
| b1 full | 1.0080 | 1.0091 | 1.0088 | 1.0100/1.0131/1.0123 | 1.0060/1.0051/1.0052 |
| b1 full q8 | 1.0070 | 1.0067 | 1.0028 | 1.0129/1.0114/1.0038 | 1.0011/1.0020/1.0019 |
| b1 sl q8 | 1.0048 | 1.0047 | 1.0038 | 1.0012/1.0034/1.0038 | 1.0083/1.0060/1.0038 |
| b1 sl | 1.0050 | 1.0014 | 1.0034 | 1.0077/1.0063/1.0075 | 1.0024/0.9965/0.9993 |
| b16 full | 1.0026 | 1.0013 | 1.0022 | ~same in both orders | |
| b32 sl | 0.9966 | 0.9977 | 0.9994 | B faster | |
| other 6 shapes | within ±0.15 % | | | | |

- **Does it flip with b_first/order?** No. At b1 full the copy (B) is slower in BOTH orders, by +0.5 % in BA and +1.0–1.3 % in AB. Prepare order changes the magnitude (part of the effect, ESTIMATED ~0.4–0.6 % at b1 full and b1 sl) but does not change the sign. The rest is a fixed B-is-second component, which matches asymmetry (c) (ESTIMATED; not separable without a run).
- **Rep position:** none. In AB at b1 full, the median ratio when B ran first in the pair is 1.0072, and when B ran second it is 1.0055. b1 sl q8: 1.0050 vs 1.0069.
- **Does it scale with buffer size?** No. In absolute terms it is ~0.7–0.8 µs at b1 full and b1 full q8, ~0.3–0.6 µs at b16 full, and ≈0 at b32 (b32 sl is −0.4 µs, i.e. favoring B). It is concentrated on the latency-bound small-batch shapes, not the large-KV ones. This looks like a fixed per-replay latency cost tied to WHERE the second side's buffers land. The microarchitectural cause (TLB, DRAM channel, L2 set alignment) is UNVERIFIABLE without GPU work.
- **Same per-shape pattern in A/A as in A/B?** Yes, and it reproduces across 3 jobs; b1 full is 1.0080/1.0091/1.0088. The 0445 np2w-vs-np2b data (B/A 1.0013 vs A/A 1.0012, per-shape REAL at T1/T8 full) is CLAIMED in HANDOFF and is not on disk here (UNVERIFIABLE), but it matches this pattern exactly.

## 3. A/A-corrected per-shape result (MEASURED; ratio = geomean AB block medians / geomean AA block medians; Welch on log block medians, 6 v 6; Holm 12 shapes)

| job | shape | AB/AA | p | Holm |
|---|---|---|---|---|
| 0428 np2c_targeted | b1 full | 0.9982 | 0.42 | no |
| | b1 full q8 | 1.0031 | 0.43 | no |
| | b1 sl q8 | 1.0014 | 0.51 | no |
| | b16 full | 1.0023 | 0.036 | no |
| | b32 sl | 0.9957 | 0.085 | no |
| | all 12 | — | — | **none** |
| np2b_targeted | b1 full q8 | **1.0064** | 0.0023 | **yes, real loss** |
| | b1 sl q8 | 1.0039 | 0.027 | no |
| 0417 wgsbalance | b32 sl q8 | **1.0079** | <1e-4 | **yes, real loss** |

Aggregate: the A/A geo is 1.0011 (CLAIMED, verdict.txt), so the np2c_targeted geomean of 1.0007 corrected is ≈ 0.9996, i.e. NOISE (ESTIMATED by dividing the two).

## 4. Cheapest control
1. **Zero GPU, do now: fix the gate.** In `abstat.py`, replace the single `aa_band` per-shape test (line 189) with a per-shape AB-vs-AA comparison: Welch t on log block medians, Holm, ratio = AB/AA. My script `ab_aa_corrected_2026-10-28.py` does exactly this and can be applied retroactively to every existing job that has an aa/ tree. I have NOT edited `abstat.py`; that is a tooling change for Yannic or the builder to accept.
2. **Diagnostic (GPU, Yannic's call, ~same cost as one A/A job):** make capture order follow the block order. In `ab_block.py:81`, change `for side in ("A","B")` to `for side in order`, then rerun A/A only for 6 blocks. If the b1 full offset goes to ≈1.000 or flips sign with the order, (c) is confirmed and the harness becomes self-cancelling. If it stays at about +0.9 %, the cause is the copy's own .so/code (e). In that case use the corrected gate (1) permanently.

## 5. How much it distorts touched shapes
The raw per-shape B/A on b1 full, b1 full q8, b1 sl q8 and b1 sl is biased against B by about **+0.4 to +0.9 % (≈0.3–0.8 µs)**, and b16 full by **+0.1 to +0.3 %**. b32 sl is biased **for** B by −0.1 to −0.35 %; the other shapes are within ±0.15 % (MEASURED, range over 3 jobs).

So any candidate that touches only b1/T8 shapes will be wrongly flagged as a loss by roughly that amount, and a b32 sl "win" of under 0.35 % is not believable without A/A correction. Aggregate bias is ≈ +0.1 % against B (A/A geo 1.0011).
