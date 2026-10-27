CLEAN — `problems/decode_layer/cand_o10h_cz_frozen.py`
CLEAN — `problems/attention_decode/cand_r10_frozen_fp.py`

## Issues

No BLOCKER, MAJOR, or MINOR candidate issue was found. No production change is requested.

### INFO — pre-existing local no-FA3 fallback limitation, not a C1 regression

- **Location:** `problems/attention_decode/cand_r10_frozen_fp.py:2988` (the local `_attn_torch` stand-in); unchanged board equivalent at `cand_r10_frozen_e.py:2964`.
- **What happens:** only when every native module was artificially disabled and FA3 was unavailable locally, the board-route Python fallback converts a CUDA tensor to `int` during CUDA-graph capture. Capture fails. The unchanged board fails at the same operation, so this is not introduced by C1. The actual separate-build fallback passed all 14 cases eagerly and as graphs.
- **Confirmation:** zero-budget candidate and board controls produced the same `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` after the first two cases. Normal late-combined-build fallback produced `ALL OK`, 14/14.
- **Fix:** none for these C1 candidates. If the local no-FA3 stand-in itself is to be hardened, make it graph-safe separately; that is outside this diff and outside the judge's FA3 path.

## Scope and provenance

- Decode MD5 `ef6539b6e0df77ad46238034eaaaa366`, SHA-256 `9cf2d3184269e17c7d2ee8d88631187937b0a3491c91020504534fd59e03b5b8`.
- Attention MD5 `ac1e5031f1d91b619799760d2c7c4988`, SHA-256 `11d7955a64fedf2458027947db5b07e15a94b977ec1ac8e5dc7195279d133523`.
- Regenerating decode through `make_o10g.py` then `make_o10h.py --fold --early`, and attention through `make_r10f.py --early`, reproduced both candidates byte-for-byte. The board-to-candidate diff is only the C1 device-source change, its flag, and documentation. All top-level Python functions are text-identical to the boards.
- Supplied results reviewed, not rerun: decode check `d30c85243acd40b6` (1.7499x, 13/13, prepare 210.7 s) and attention check `14b598ee5af748d9` (2.0681x, 16/16).
- I did not invoke `okc`, read any `PRESUBMIT_*` file, or modify an existing candidate/source file. Local jobs used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4.

## C1 diff, query math, and scale

The changed decode code is at `cand_o10h_cz_frozen.py:4711`, `:4854-4868`, `:5116-5166`; the attention equivalents are at `cand_r10_frozen_fp.py:466`, `:644-658`, `:1069-1119`.

- Each query is formed as `z = 32q`, `hi = E4M3(z)`, `lo = E4M3(z - hi)`. The two formerly zero halves of the A operand carry the residual for the other row group. KV-head 0 and KV-head 1 accumulate separately and the hi/lo contributions are added. There are still four FP8 MMA calls per n-tile.
- The effective scale is `sm_scale * qk_scale_factor * log2(e) * k_scale / 32`, exactly canceling the split scale. This matches the reference's natural-softmax exponent after dequantizing K by `k_scale`.
- RMSNorm bounds a component to approximately 8, so the valid `|32q|` domain is approximately 256, below the E4M3 finite maximum 448. Directed conversions at the scaled ±448 boundary were exact; finite saturation and both signs were checked beyond it. Negative zero becomes positive zero, which has no QK numerical effect.
- Actual CUDA conversion probes covered all 65,536 BF16 bit patterns, 1,992,328 finite random FP32 bit patterns, directed zero/sign/subnormal/boundary values, and 2,000,000 uniform values in [-16, 16]. In the normalized-range sweep, **zero** hi/lo results were worse than direct E4M3; maximum absolute error was 0.0625 versus 0.5 for direct E4M3. No finite input produced a NaN. Loss was seen only for out-of-contract large magnitudes, not for the RMSNorm domain.
- The folded max transformation `max(s * sc) = max(s) * sc` was exact for all **3,600,135** tested finite FP32 score/positive-scale combinations, including negative maxima and subnormals. The intentional one-FMA rounding difference was at most `3.815e-6` in exponent argument. A direct 50-case hi/lo-only versus fold+early A/B gave identical cache bytes and zero counters, with worst output relative L2 `3.156e-4`.
- Zero-query tests force uniform attention over every visible key, and one-component signed/spike queries exercise head mapping and the magnitude limit. These, page/tile tails, split/group merges, and new-token attention all passed. No key range is skipped.

Direct numerical evidence:

| Suite | Result |
|---|---:|
| Decode C1, 84 shape configurations x 5 C1 configurations | 420/420, worst FP64-emulation relative L2 `1.08e-3` |
| Attention C1 edge/page/split/scale/zero/spike suite | 274/274, worst `1.318e-3` |
| New cache entries and untouched rows | New entries passed reference checks; all other rows bit-identical |

## Early cp.async reorder and synchronization

The prologue is issued before query preparation (`cand_o10h_cz_frozen.py:5116-5123`, `cand_r10_frozen_fp.py:1069-1076`). It touches only each warp's K/V stage ring. Query and new-token areas are disjoint, and cached loads address positions below `seq`, never the new row written by `new_kv8`.

The existing query `__syncthreads()` remains before A-fragment reads. Each tile's `cp.async.wait_group` precedes `__syncwarp()` and consumption; the final `cp_wait<0>()` precedes new-token attention. Static ordering checks passed for both files. C1 contains no `griddepcontrol`; every host PDL/launch function is unchanged from its board.

| Check | Production candidates | Positive controls |
|---|---|---|
| racecheck | 0 hazards, 0 errors/warnings on both files, two shapes each | Shared-race mutations: 1,678 decode and 1,679 attention errors |
| memcheck | 0 errors on both files, two shapes each | Invalid async-source mutations: 34 errors each |
| synccheck | 0 errors on both files, two shapes each | Branch-divergent barriers: 64 errors on each, including "Divergent thread(s) in block" |

## Judge-like replays

Every case captured `kernel_fn` once. Every replay used newly seeded inputs, a 256 MiB L2 flush immediately before replay, and the full problem `reference.check_implementation` on that replay. No output was cached for checking.

| Problem / suite | Cases | Replays | Result |
|---|---:|---:|---|
| Decode token buckets | 32 | 96 | 96/96 PASS |
| Decode T256 full+sliding at 80K | 2 | 4 | 4/4 PASS |
| Attention full, every B1..B32 | 256 | 512 | 512/512 PASS |
| Attention sliding and page edges | 88 | 176 | 176/176 PASS |

Decode coverage includes T = 1, 8, 16, 32, 33, 64, 128, 256 in full and sliding modes, q_len-8 verify forms, and short full-attention B32 (ctx 500/2,000) and B33 (ctx 3,000/20,000). The 80K T256 checks used CPU-streamed fresh inputs and a bounded reference-generator temporary to fit the 8 GiB job cap; validation was not reduced.

Attention full coverage is every batch 1-32 at ctx 500, 3,000, 20,000, and 80,000, each with `kv_scale` 1 and 1/64. Sliding/page-edge coverage adds window cases and pages 16/64. Of the full cases, 254 ran C1 and 2 ran SL; the remaining routes are also recorded in `/tmp/c1q_attention_replay_full.json`.

## Fresh-seed routing near-miss reproduction

The statistic is the reference's largest biased-score margin above ninth best for a dropped local reference top-8 expert, exactly the KEEP near-miss metric.

| Shape / file | Seeds | `check_routing` failures | KEEP > 0.015 | > 0.02 | > 0.03 |
|---|---:|---:|---:|---:|---:|
| B32 ctx 2,000, kv 1/64, board | 2,500 fresh | 0 | 12 | 0 | 0 |
| B32 ctx 2,000, kv 1/64, fixed | same range | 0 | **0** | **0** | **0** |
| B33 ctx 20,000 mixed, board | 2,500 fresh | 0 | 18 | 2 | 0 |
| B33 ctx 20,000 mixed, fixed | same range | 0 | **0** | **0** | **0** |

The fresh ranges were 1,800,000-1,802,499 and 1,900,000-1,902,499, not the handoff's search seeds. This independently reproduces the claimed removal of the measured near-miss tail.

## Prepare time and fallbacks

Decode used the actual candidate prepare logic with virtual slow-node build costs, failures raised after the full attempted build, and scored eager+graph correctness after each scenario.

| Scenario | Simulated prepare | Correctness |
|---|---:|---:|
| x1.15, no failure | 214.5 s | 12/12 |
| x1.15, late CSL2 | 239.0 s | 12/12 |
| x1.15, late SWV | 239.0 s | 12/12 |
| x1.15, both combined builds | 239.0 s | 12/12 |
| x1.30, all optional builds late | **270.0 s** | 12/12 |
| x1.00, late CZ | 208.0 s | 12/12 |
| x1.15, combined and mandatory C1+SL failures | 240.2 s | 12/12 |

The mandatory-failure scenario ended with C1, SL, and optional modules absent and every optional route removed; all 12 scored cases still passed. Attention's independent late-failure simulator covered 24 scenarios and had a worst prepare of **250.2 s**. Its separate-build fallback passed 14/14. PDL ordering is unchanged, and no failed module remains selected.

## Coverage limits

Local execution was on an RTX 5070 Ti / sm_120. Native H200 performance was not inferred from local timing, and the supplied H200 check results were not rerun. Prepare-time slow-node figures are conservative simulations with real route decisions and correctness checks, not physical slow-H200 measurements. These are coverage limits, not newly found source defects.
