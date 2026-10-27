# r13 TMA probe — what it measures and how to read it

One question: **does a TMA 1D bulk stream beat our LDG stream on the 12-bit packed bf16 weight planes, and how
much of that feed can a decompressing consumer keep?**

Context: `dev/research/BF16_GAP_vs_public_2026-10-27.md` (E0/E2). At m <= 32 our lzk rows read the packed planes
with `ld.global.nc.v4` and land at 57-71% of the 4.8 TB/s floor while public rows land at 65-79%. A MoE lane
(`problems/moe_w4a16/r21/r21b_post.py`, `[smb]`) measured TMA 1D bulk at 3.7-4.05 TB/s vs LDG 3.17-3.55 on the
same judge. This probe repeats that comparison on *our* bytes with *our* access pattern, then adds the decode.

## Cases

Every (layer, m) the board routes to `lzk`, i.e. where the weight bytes really are the 12-bit planes:

| layer | m | packed | board row |
|---|---|---|---|
| pooler | 1, 8, 16, 32 | 50.3 MB | Z2 / Z0 / Z5 / Z39 |
| qkv_gate | 1, 8 | 28.3 MB | Z17 / Z17 |
| unpooler | 16, 32 | 50.3 MB | Z36 / Z39 |

`o` is excluded: r12 has no 12-bit path for it. Each case encodes the judge's own weights (`reference.generate_weights(5151)`
sliced to `out_features(layer, m)`) with `cand_r12_a._lzk_encode`, so the stream sizes are the real packed sizes
(12.01 bits/weight), not a synthetic buffer.

## Variants

| name | what it is |
|---|---|
| `a` | the board row for that shape (`cand_r12_a.LZK_TABLE`), run through the judge's `check_implementation` **and** `_lzk_verify` before timing. This is the reference the rest is compared to. |
| `Lp` | **our kernel's W access pattern, loads only**: grid = one CTA per 16-row block, 8 warps, warp `w` takes chunks `w, w+8, ...`, each lane 3 x 16 B per (block, chunk) (2 low-byte uint4 + 1 code uint4), `ld.global.nc.L1::no_allocate`, no decode, no MMA. This isolates "our pattern at feed-only cost". |
| `Lc` | best-effort LDG: 4 CTA/SM x 256 threads, unroll 8 x 16 B, one contiguous range per CTA (r21b's `ldg_stream`). |
| `Li` | same, 64 KB blocks round-robin across CTAs (interleaved). |
| `T32c` | TMA 1D bulk ring, 32768 B ops, 4 stages, contiguous per CTA, 1 warp. |
| `T36c` | TMA 1D bulk ring, 36864 B ops, 4 stages, contiguous, 1 warp (= r21b's `T37c` geometry). |
| `T64c` | TMA 1D bulk ring, 65536 B ops, 3 stages, contiguous, 1 warp. |
| `T36i` | 36864 B, 4 stages, **block-interleaved** across CTAs. |
| `T64w` | 65536 B, 3 stages, contiguous, but 8 warps (the feed baseline the decoders use, so `d/c` compares like with like). |
| `d64w` / `d32w` / `d32i` | TMA feed **plus the 12-bit -> bf16 decode of every record out of smem** (`dec8`, the exact `lzk_kernel` decode; chunk-per-warp split; no MMA, no store). opb 64512 / 32256 / 32256 B, 3/4/4 stages, 8 warps, `d32i` interleaved. |

The TMA ring is `r21b_post.py`'s `tma_stream` protocol unchanged: mbarrier ring, `cp.async.bulk.shared::cluster.global`
with an `L2::evict_first` cache-hint policy, 1 CTA/SM (grid = SM count). Only the decode consumer and the op sizes
are r13's.

`decode variants use opb a multiple of 1536 B` (one lzk record = 96 uint4) so the record -> stage mapping is exact.
The last stage of a stream is usually a partial op; the decoder still walks `opb/1536` records, so it decodes a few
records of stale ring data at the very end. That is deliberate: it costs the same instructions and keeps the loop
shape uniform, and the result is XOR-accumulated into `sink` which is only written on an impossible magic value.

## Timing (the judge's, as r21b does)

* CUDA-graph capture of the call, replay timed with events.
* 256 MB `sum()` read **before every replay** (cold L2; H200 L2 is 50 MB).
* `--reps 28` default, two interleaved rounds (forward order, then reverse) = **56 replays per variant**, median.
* An **empty graph** (`tiny.add_(1)`) is timed once and subtracted from every row (`net=`), the same ~4 us replay
  overhead correction the judge applies to both sides.
* TB/s is on **packed bytes** / net time. `% of peak` uses the theoretical HBM bandwidth read from the device
  (`memoryClockRate x 2 x busWidth/8`), 4.80 TB/s on H200.
* The 512 MB `[cal]` block runs the node comparison: `Lc/Li/T36c/T64c` on a fresh 512 MB buffer. r21b measured
  ~4.4 TB/s there; if this node cannot reproduce that, treat the per-case numbers as node-limited, not variant-limited.

## Reading the `[bf16tma]` line

```
[bf16tma] pooler    m=1     50.3 a= 65.54 b=Li/63.49us(0.97) c=T32c/63.49us(0.97) d=d32i/64.38us(0.98) keep=0.99
```

* `a` = our kernel, us (raw, includes the empty-graph overhead — compare with `b/c/d` the same way).
* `b` = best LDG variant, `c` = best TMA feed, `d` = best TMA+decode; each printed as `name/us(us/a)`.
* `ratio = variant/a`: **< 1 means the variant is faster than the board kernel**. That is the "is there a win" number.
* `keep = c/d`: fraction of the pure-feed throughput the decompressing consumer retains. ~1.0 means decode is free
  behind the feed (memory-bound, spare ALU); < 1 means the consumer, not HBM, is now the limit.
* `b vs c` is the clean headline: same bytes, same graph timing, LDG pattern vs TMA bulk.

## Caveats

* **Local 5070 Ti numbers are meaningless for the decision.** 50 MB does not fit its 48 MB L2 and its peak is
  ~0.9 TB/s, so every variant saturates at ~0.85 TB/s and the table is flat by construction; the local run exists
  only to prove every path compiles, captures and measures on sm_120a. The H200 run is the measurement.
* `Lp` uses `blockIdx.x % sms` as the stand-in for `%cluster_ctarank` (the board kernel derives the L2 evict policy
  from the cluster rank) and applies no L2 policy at all. It measures the *address pattern*, not the policy.
* `Lc/Li/T36c/T64c/T32c` are feed-only: they prove what the memory system can do, not what a kernel can use, which
  is exactly why `d` exists.
* The decode variants check the *decode instructions*, not the output: nothing is stored and the XOR accumulator is
  only compared against a magic constant. Correctness of the packing/decode pair is already established by `a`
  (which runs the judge's `check_implementation` and `_lzk_verify` inside this probe).
* 1 CTA/SM is the `[smb]` geometry and the one a persistent lzk-style kernel would use; it is not the only possible
  TMA geometry. If `c` wins at 1 CTA/SM, more CTAs/SM is a separate question (smem is the limit: 64 KB x 3 stages =
  192 KB of the 227 KB opt-in).
