# M0 / M0b: portable WGS MoE (+ Arm A) in SGLang's NVFP4 MoE path (serving Rank A), status 2026-11-03 ~01:20 UTC

Builder: Opus (B-M). Plan: `dev/research/FINAL_PUSH_20261102/SERVING_PLAN_20261103.md`, Rank A. T3 decisions of
2026-11-02 ~23:59 UTC applied: M0b built next to M0; Arm A switchable at module load, default on. The old rehearsal
artifact (`serving/rehearsal_2026-10-30/`, c1b) and the serving/sglang working tree are untouched. Labels: MEASURED /
CLAIMED.

## Two artifacts, one generator

| variant | module md5 | patch (git format vs a55ab7d) | rounding of each completed expert GEMM output |
|---|---|---|---|
| **M0** (`out/`) | `5453ff5a867766b302044c4b38dd9d66` | `out/patch_m0.diff` `aa615b1a…` (208,671 B) | the body's own: `bf16(acc * g)`, one rounding |
| **M0b** (`out_m0b/`) | `e90eed55f46c6bc2f66b48912273c6bc` | `out_m0b/patch_m0b.diff` `ca839478…` (209,695 B) | **stock Marlin's**: `bf16(acc)`, then `* bf16 g` -> `bf16` |

**Shared inputs.**
- Generator `make_port_m0.py` (`2234e5a3…`; `--check` reports staleness) and tail `port_tail_m0.py` (`92e226ec…`).
- Body `problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py` (`feadf4d1`): keell portable WGS, judge
  1c51e51c, plus Arm A (judge fdd88134). Full per-file md5s are in `out*/MD5SUMS`.
- Hooks, the same in both:
  - `_process_weights_for_marlin` calls `prepare_layer(layer, group_size=...)` before the Marlin repack and frees the
    six checkpoint parameters on success;
  - `_forward_marlin` returns `fast_moe.forward(...)` after the stock pre-expert norm;
  - `environ.py`: `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)` and
    `SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A = EnvBool(True)`.
- `MuseSpark1xMoE._reduce_and_unpool` and its real all-reduce (`models/muse_spark.py:760`) are untouched.

**Arm A switch.** It is read once per process at the first prepared layer. Off builds `-DOKC_WGSDAI=0`, the deferred
base protocol. **Arm A default (on) is pending the decode A/B**
(`dev/research/FINAL_PUSH_20261102/PREREG_DECODE_SWAP_p3sow9.md`). Decode check 65a735ce showed no gain at T=128 and
+7.4 ± 2.7 µs at verify-32 full, against −2.0..−2.9 µs on the MoE board at bs128.

**M0b moves numerics TO stock, not to lower precision.** It reproduces stock SGLang's own rounding (Marlin's
`write()`: `res = bf16(acc); res = __hmul2(res, global_scale)`). The output-match gate is the reason: serving admission
depends on agreement with stock across 60 layers. The kernel-board files never see this: the `OKC_MRND` define exists
only in M0b's CUDA text, defaults to 0 there, and only the serving tail passes `-DOKC_MRND=1`. In `wgs_epi_tile` the
change is `bf16(d4 * gsc)` -> `bf16(float(bf16(d4)) * gsc)` for phase-A gate/up and phase-B y. `d4 = acc * 2^-62` and
`gsc = g * 2^62` are exact powers of two, so this equals `bf16(bf16(acc) * g)` in the normal range. The dead `OKC_YBF`
branch is untouched.

## Contracts implemented (plan Rank A)

- **EP offset.** The bank packs local tensor indices 0..31. Runtime ids stay global, and the kernel masks them to
  `[layer.local_expert_offset, +32)` (signed compare, so -1 and out-of-range ids are non-local). The expert map must be
  that contiguous block (`_check_ep`), so it is never applied twice.
- **One bank.** One WGS bank per layer: plain 864 MiB, or SC6 840 MiB where every scale byte is in 0x40..0x7F and PRMT
  holds (the board prepare's rule). Every unused ABI slot aliases the bank. Packing is per expert into a preallocated
  buffer.
- **BF16 boundaries.** Completed gate/up, the SiLU product and completed down are BF16, and so is the output; M0b also
  rounds stock's way.
- **Scratch once per lane.** One scratch per device, valid for one serialized forward stream (two-batch overlap would
  need its own).
- **Startup safety.**
  - The build runs in a child process under a 1200 s deadline.
  - Any failed check, build or self-test leaves the layer wholly stock, before anything is freed.
  - Self-test on the real layer weights against the oracle with the kernel's own rounding: T = 1..385 once per
    (device, build), T=128 for each later layer, plus a no-local-route batch that must return exact zeros.
  - Bound: **M0b 6e-4** rel L2 (T3's target, the double-rounding model's prediction); M0 1e-3.

## Evidence (local; the WGS kernel is sm_90a-only and has NOT been executed)

- **Patch rules (MEASURED):** `serving/tools/check_patch.py` reports CLEAN for both patches: 28.3 % / 28.4 % of the
  720 KB limit, longest added line 367.
- **Applies to the pinned base (MEASURED):** `patch -p1` on the three a55ab7d hook files (`git show`, read-only)
  reproduces all four overlay files of each variant byte for byte.
- **Token-level proof (generator asserts).**
  - Both variants copy CUDA_SRC verbatim except 9 whitespace-wrapped asm lines (asserted token-identical).
  - M0b's kernel text equals M0's plus the `OKC_MRND` define and two `#if OKC_MRND` / `#else <M0 lines>` / `#endif`
    blocks; taking every `#else` branch gives back M0's text byte for byte.
- **Preflight matrix** (MEASURED, judge nvcc 13.0.88, `preflight/*.preflight.log`):

| build | compared with | result |
|---|---|---|
| M0, Arm A on, SC6 / plain | `cand_wgs_armA.py` (judge fdd88134) | device code IDENTICAL / IDENTICAL |
| M0, Arm A off (`-DOKC_WGSDAI=0`), SC6 / plain | base `cand_keell_p.py` (judge 1c51e51c) | IDENTICAL / IDENTICAL |
| M0b, `OKC_MRND` at its default 0, SC6 | M0, Arm A on | IDENTICAL |
| M0b, MRND=1, Arm A on, SC6 / plain | M0 | PASS: regs 96, spill 0; MBAR / FENCE / BAR / ARR / HGMMA / LDS / LDG / STG counts unchanged; instr +864 (24,527 -> 25,391; plain 24,191 -> 25,055) |
| M0b, MRND=1, Arm A off, SC6 | M0, Arm A off | PASS, the same pattern (+864 instr) |

  In every M0b build each release atomic (`REDG.E.ADD.S32.STRONG.GPU`: 45 with Arm A, 46 without) sits behind
  `MEMBAR.ALL.GPU` with no branch target in between (script check on the dumped SASS).
- **Judge image on this PC's sm_120 card** (MEASURED, `tests/image_check_m0.py --variant m0|m0b`): both runs report OK.
  - B (contracts, 27 / 27 per variant): every refusal, norm-gain exactness, banks of 864.0 / 840.0 MiB with aliased
    slots, the off-SM90 fallback leaving every checkpoint tensor bit-identical, hooks, env defaults, the Arm A switch
    building `-DOKC_WGSDAI=0` only when off, `-DOKC_MRND=1` only in M0b, and the tolerance per variant.
  - A (the module's oracle against actual stock Marlin): same layer tensors, unequal gate/up global scales, EP offsets
    0 / 96 / 224, T = 1..256, skewed, no-local; 17 cases plus zeros.

| oracle | rel L2 vs stock Marlin | bit-identical outputs | pre-registered rule |
|---|---|---|---|
| M0 (single rounding) | 5.82-5.99e-3 | 28-30 % | <= 7e-3 (the known gap): OK |
| **M0b (stock double rounding)** | **2.25-5.96e-4** | **97.0-99.6 %** | **<= 6e-4: OK** (worst case T8 lo0 at 5.96e-4, at the edge) |

  Refinements that emulate Marlin's ~2^-119 accumulator offset (subnormals, with and without flush-to-zero) are
  identical to the plain double-rounding model on these data (run 3), so M0b uses the plain form. FP32 vs FP64 oracle:
  2.7-3.1e-4.

## CLAIMED cost of M0b

The epilogue only: +2 instructions (one F2F to BF16 and one BF16 widen) per completed output value. Phase A does this
for gate and up, phase B for y; the stage hot loop's synchronization and memory instruction counts are unchanged
(table above). The CLAIMED cost is <= 0.2 µs per MoE call at T=256 and less at small T.

The code is +864 instructions (+3.5 %) across the per-n-tile instantiations, so a codegen / i-cache term of unknown
sign is possible. Arm A showed ±1-2 µs effects of that kind. Measure it in the box batch (M0 vs M0b, same weights).

Risk: the 6e-4 self-test bound sits at the edge of the model's measured worst case vs Marlin. The self-test compares
the kernel with an FP64 oracle, so less noise is expected (CLAIMED). If a real-weight layer exceeds it, that layer
stays stock (safe); T3 can loosen the bound if the H200 run shows a systematic level just above it.

## Arm A in decode: mechanism ideas (no builds; CLAIMED)

1. **The decode file's WGS kernel is a different tuning** (MEASURED source diff of `MOE_CUDA_SRC` vs the board's
   `CUDA_SRC`): per-unit stream-K costs `OKC_WGSU` / `OKC_WGSUB` = 160 / 140 vs 80 / 70, plus the B4FIN / PT code
   (183 decode lines vs 73 board lines differ). The CTA ranges, and so which whole-unit releases Arm A moves, differ.
   The board's bs128 gain need not transfer.
2. **Codegen.** Arm A perturbs scheduling of the whole kernel. The board's bs8 / bs16 shifts had no timing change
   behind them, so effects of about ±1-2 µs of either sign are plausible on another revision; +7 µs is outside that
   alone.
3. **In-chain store drain.** In decode, dirty L2 lines from attention and dense (KB G-2: +3 µs per 8 MB in chain) slow
   the xB store acks. The segment-end `MEMBAR.ALL.GPU` then stalls the warpgroup longer than on the isolated board,
   more so at T=256, where n-tile-8 units issue 16 xB stores per thread.
4. **Earlier x traffic.** Eager doneA lets phase-B x copies (N_pad x 512 B, about 32 KB per stage at T=256, the size
   of a weight stage) start while the slowest CTAs are still in phase A. That can stretch the A->B tail at T=256 more
   than at bs128.
5. **PT / b4 cannot be it.** At T=128 / 256 only the main build runs (no PT; the cuBLAS successor is not PDL-launched).
   The cheapest discriminator: a MoE-board check of the decode's own WGS source (WGSU 160) with and without DAI, or one
   box nsys per-CTA phase timeline.

## Still to do (box with Yannic's GO / reviews)

- H200:
  - the load-time self-test of both variants on real weights (kernel vs oracle; log the measured rel L2);
  - M0 / M0b vs Marlin on retained real-weight shards (late-layer scales);
  - graph capture and replay of `_run`, including the cooperative launch next to NCCL streams;
  - the 2,000-replay soak per serving shape;
  - startup (60 layers + cold JIT);
  - SC6 eligibility of the real scale bytes;
  - M0 vs M0b timing.
- Reviews: R-S BF16 / scales / norm rules plus the M0b rounding argument, R-K adapter review of the exact artifacts.
