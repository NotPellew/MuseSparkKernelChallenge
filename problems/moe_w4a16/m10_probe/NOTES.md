# M10 probe — does the NVFP4 block-scale payload turn into time?

Backlog **M10**: losslessly re-encode the E4M3 block scales as a 5-bit index per matrix (−4.17 % of the
expert byte stream, 0 escapes measured, `VERIFY_bundling_deepseek_2026-10-27.md` §2). The two verifiers
disagree on whether fewer bytes reach the clock at bs16/32, where dequant + MMA is nearly co-bound with
the loads (`VERIFY_bundling_grok_2026-10-27.md` §3). Both reports name the same decider; this is it.

Everything lives in this folder. **No file outside `problems/moe_w4a16/m10_probe/` was touched.**

| file | what it is |
|---|---|
| `m10_kernel.py` | copy of `problems/moe_w4a16/r20/cand_r20_fc.py` (board family) + the two probe knobs below |
| `m10_probe.py` | the driver: judge generator → board `_fused()` pipeline → CUDA-graph replay timing → table + verdict |
| `H200_COMMAND.md` | the exact queue command and its expected runtime |

## The decision rule (fixed before the run)

> **ADOPT M10 only if the FULL pipeline with the 160 B payload and the dummy unpack is ≥3 % faster than
> 256 B at BOTH bs16 and bs32**, and `wonly` confirms the byte effect at both sizes.

Encoded in `m10_probe.py` as `full(160)/full(256) <= 0.9700` at each bs, plus `wonly(160)/wonly(256) < 1`.
Anything else is `[m10] VERDICT DROP`.

## What each variant changes

Both knobs are **compile-time** and ride in the existing `dss`/`DSSE` bit field of `moe_gemm`
(the r14 lab-probe machinery that already carries `PR`, `LH`, `XR`, `DFC`, …). Every r20 variant has
`dss < 2^28`, so it decodes `SPC = 0`, `SPLUT = false` and is unchanged.

| knob | bits | decode | variants |
|---|---|---|---|
| payload | `+ 2^28 * spc` (0/1/2) | `m10_kernel.py:1337-1338` → `SPB = 256 / 192 / 160` | 3 |
| dummy unpack | `+ 2^30` | `m10_kernel.py:1339` → `SPLUT` | 160 B only |
| loads-only ("wonly") | `+ 65536` (pre-existing r14 `PR = 1`) | `m10_kernel.py:1329` | ×2 modes |

What the payload knob actually changes — the **scale bytes read per row block per k256 super-step**
(each row block is 16 rows × 4096 values = 2 KB of codes + 256 × 1 B scales today):

| line | r20 | probe |
|---|---|---|
| `m10_kernel.py:456` | — | `SPU = SPB/16` = 16 / 12 / 10 uint4 per step |
| `:457` | `SSB = NSUP*16` (row-block stride) | `SSB = NSUP*SPU` |
| `:458` | `SSTEP = 16` (super-step stride) | `SSTEP = SPU` |
| `:479-480` | lane window `g*2 + (tig>>1)` ∈ [0,16) | same, `% SPU` → 12 or 10 distinct windows |
| `:883` | `scale2x<SFGEN>` (PRMT + IMAD) | `scale5(...)` = 2 × (5-bit field extract + smem LDS) when `SPLUT` |
| `:437-443` | — | `scale5`: `funnelshift_r` 5-bit field + `lut[e]` (smem, 32-entry bf16×2 table) |
| `:1356,1364` | LUT slot only for `SFGEN` | also for `SPLUT` |
| `:1717,1741` | `Variant` | + `lut` flag = 1 for every probe variant, so **all three payloads reserve the same 1 KB smem** and cannot differ by occupancy |

The code path (`wq` addressing, MMA, epilogue, DF/PDL, combine) is byte-for-byte the r20 kernel. The
variance is *only* the scale chunk width, i.e. exactly the quantity M10 claims to shrink.

### What the three payloads are

* **256 B** — today. The board kernel for that shape (bs16 → K1 `(8,4,2,1,…)`, bs32 → `(8,2,2,2,…)` of
  `DEFAULTS`, K2 likewise, `pdl=163` DFL, `c1=c2=2`). The 5-bit/6-bit formats do not touch the codes, so
  the code stream is identical in all three variants and only the scale stream shrinks.
* **192 B** — the 6-bit size (256 × 6/8). Real bytes, truncated to the first 12 windows. **Scales are
  garbage by design** (no encoder is built; correctness is out of scope for this probe).
* **160 B** — the tight 5-bit size (256 × 5/8), 10 windows, **plus** the dummy unpack: per scale one
  5-bit field extract + one smem LDS from a 32-entry bf16×2 table, i.e. the 6-ops-per-2-code-words
  model of `VERIFY_bundling_deepseek` §3.2 (`2 × (SHF + LOP3 + LDS)` vs today's `PRMT + IMAD`). The
  values are garbage; the *cost* is the modelled one.

**Read this before quoting the 160 B result:** a 160 B chunk is 2.5 sectors of 64 B, so on a 32 B-aligned
stride it fetches **3 sectors — the same DRAM traffic as the 192 B chunk**. The probe does not pad it
(Grok's alignment objection, §3.1, measured rather than argued). So the 192 → 160 column difference is
essentially the unpack cost, and 160 B cannot beat 192 B on bytes. That is a property of the format, not
of the probe.

## How the run works

1. `gen_weights(5252, 256)` = the judge's `reference.generate_weights` arithmetic (same RNG call order;
   `--smoke` cuts it to the 32 local experts to fit the local card). `generate_input(bs, "ep8", seed,
   "normal", "busiest")` = the scored routing (rank busiest ⇒ experts 0–31 are the busiest GPU's).
2. `_repack` (the board's lossless L9/L13 repack), then one scale tensor per payload (192/160 are byte
   slices of the real one; the code tensors are shared, never copied).
3. A one-off **fidelity check**: the 256 B `full` pipeline is compared to the fp32 torch reference. If it
   is not the board kernel any more, the run aborts (`rel L2` is printed; expect ~1e-4).
4. One CUDA graph per (bs, payload, mode) around the board's own `_fused()` (K1 → K2 → combine), plus one
   combine-only graph per bs.
5. Timing: **60 replays** per graph, a **256 MB cold-L2 read** (`torch.sum`) replayed immediately before
   each one on the same stream, CUDA events around the replay only, variants **interleaved** (ABCABC,
   order reversed on odd rounds) so drift and position cancel. The first 8 replays are warm-up.
6. Reported per bs: `wonly`/`full` medians in µs, p10, ratio vs 256 B, the GEMM-only time (pipeline minus
   the separately timed combine), effective GB/s over the touched experts, and bytes moved.

## How to read the output

```
[m10] bs=32  touched experts=16  combine=20.4 us  (256 B full: median 136.2 us, MAD 0.30 %)
   payload  unpack |  wonly us     p10    /256 |  full us     p10    /256 |  gemm us    /256 |    GB/s bytes MB
     256 B   bytes |    77.1      76.9   1.0000 |   136.2     136.0   1.0000 |   115.8    1.0000 |  3952.0    457.8
     192 B   bytes |    74.0      73.9   0.9598 |   134.1     133.9   0.9846 |   113.7    0.9819 |  3953.0    445.9
     160 B  5b LUT |    73.9      73.8   0.9585 |   134.9     134.6   0.9905 |   114.5    0.9888 |  3866.0    439.8
```
(the numbers above are illustrative of the shape of the table, not a measurement)

* **`wonly /256` < 1** — the byte saving is visible in a loads-only kernel: the memory system really
  moves less. If this is ~1.00, the bytes are not reaching DRAM at all and the idea is dead on arrival.
* **`full /256`** — the number the rule uses. `full` vs `wonly` is how much of the shape is compute
  (bs16/32 on H200: `wonly` ≈ `full` − 10…20 µs). The closer `full` is to `wonly`, the more the byte cut
  converts; where the GEMM is compute-bound the cut buys nothing and the unpack tax is a straight loss.
* **`gemm /256`** — the same without the combine kernel (a third launch M10 does not touch). If this
  clears 0.97 at both bs while `full /256` does not, that is a near miss for a human to weigh; the
  verdict line deliberately stays on the measured pipeline, which is also how the verifiers computed
  their +3.7 % per-shape ceilings (gain ÷ shape time).
* **`GB/s`** — should be flat across payloads (same stream, fewer bytes). A GB/s that *drops* with the
  payload means the narrower chunk broke the access pattern (alignment, sector split).
* **`MAD`** — median absolute deviation of the 256 B `full` replays. A 1–2 % effect needs this well
  under 1 %; if it is not, raise `--reps`.
* `[m10] VERDICT ADOPT|DROP` — the rule, evaluated on `full`. `ADOPT` requires both bs to pass.

## Fidelity notes and limits (read before trusting a number)

* The **256 B column is the board kernel** for that shape, plus 1 KB of reserved smem (see the `lut` flag)
  and a one-off LUT init that all three variants pay. The check at step 3 proves the semantics.
* **Only the scale stream differs.** Codes, x, MMA, epilogue, DFL/PDL and the combine are untouched.
* The judge subtracts ~4 µs of fixed replay cost from both sides. Since `(a−c)/(b−c) < a/b` for
  `a < b`, that correction *favours* the smaller payload; the probe reports raw replay times, so its
  ratio is the **stricter** number.
* One routing seed per size (`--seed`). The saving is proportional to touched expert bytes, which the
  table prints; a ±3 % decision does not need the judge's per-repetition routing variation.
* bs16/bs32 use the board's own bucket configs (`DEFAULTS[16]`, `DEFAULTS[32]`), grid = `2 × #SM`.
* Not measured here: the encoder (`prepare`, untimed, ~1–3 s for 113 M scales per
  `VERIFY_bundling_deepseek` §4), the per-matrix table fallback (0.4 % of matrices), and bs1/8/128/256
  (bs256 is compute-bound, so M10 would lose there — the format would be gated to buckets ≤ 64).
* `--smoke` is the local sm_120 build: 32 experts, 3 reps, timing from a shared GPU — its table and
  verdict are meaningless by construction; it only proves the code path runs.
