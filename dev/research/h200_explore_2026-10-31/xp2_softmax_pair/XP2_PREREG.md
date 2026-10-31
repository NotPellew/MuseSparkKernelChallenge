# XP2 pre-registration: does ONE shared max/rescale across TWO key tiles save useful consumer work, after paying for the longer score lifetime?

Written 2026-10-31 (UTC, before any H200 data). Sealed by the md5 of this file in `MD5SUMS`; the job refuses to start on any md5 mismatch.
**DIAGNOSTIC / mechanism experiment.** Not candidate qualification, not a board or serving claim, no okc, no ALLOWED_BASES, no candidate path.
Source idea: `dev/research/h200_blind_ideas_astra_2026-10-31.md` idea 3 (md5 `f311a8aa130014bfe9b9283835012994`, sealed independent; it has no hardware
measurement). The implementation lane may compare history; the researcher was not steered.

## Question (one)
Per pair of 64-key tiles, grouping 2 does `m'=max(m,max s1,max s2); a=exp(m-m'); l'=a*l+sum p1+sum p2; u'=a*u+p1*V1+p2*V2` instead of two standard
online updates. In real arithmetic the result is identical. Does removing one u-rescale, one alpha exp, and one set of max/route shuffles per pair beat
the cost of holding tile 1's probabilities (and both score tiles) until the joint max is known, in a consumer-only mapping that is realistic for decode
(d = 64, 8 or 64 queries, 64-key tiles, BF16 PV on the tensor core, u in registers)?

## What is controlled (identical in both arms, asserted, not assumed)
- **Consumer-only; QK is OMITTED IDENTICALLY.** The score tiles are precomputed FP32 raw logits. Both arms stage the same two score tiles + two V tiles in shared
  memory with the same code, then run: score loads -> row max -> alpha -> `p=ex2(s*log2e - m*log2e)` -> BF16 P -> `mma.m16n8k16` (swap-AB: `u^T[d][q] += V^T[d][key] P^T[key][q]`, A via
  `ldmatrix.x4.trans`) -> final `BF16(u/l)` (IEEE division). Every key and value of every tile is consumed. NOT a full-attention speedup; no claim about decode.
- **Only the grouping differs** (`template <NB, G, TAG>`): G1 = two standard updates back to back; G2 = one joint update per pair. Both arms load BOTH score tiles into registers
  before the first max (a `volatile` pin stops the compiler sinking tile 2's loads in G1), same LDS / LDSM / HMMA counts, same dynamic smem, same `__launch_bounds__(256,2)` (128-register cap),
  same grid (one wave: SMs x occupancy CTAs), same epilogue. Odd trailing tile = plain single update in both. Extra live state that G2 needs and G1 does not (tile 1's BF16 P) is the cost
  under test, reported as registers/spills, never hidden.
- **Displaced work, all counted (STATIC, SASS delta G1-G2 of the whole kernel = the pair body, since tail/init/epilogue are identical; MEASURED by compile, not by time):**
  NB=1: MUFU +1, SHFL +4, FMUL +18, FMNMX +2, FFMA +1 = 24 warp-instructions per pair (nvcc 13.4 and 13.0.88 agree); NB=2: 40 (13.4) / 48 (13.0.88). The l-rescale is fused into one FFMA in both arms (no saving there).
  The G1 pair loop spans about 300 static SASS instructions at NB=1 (the G2 loop is rotated differently, so its span is not comparable), so the removable issue work is at most about 8% of the loop: a gain beyond that needs the removed
  mma -> rescale -> mma dependency, not just issue slots.
- **Prior from history (MEASURED in other, FP8-wgmma kernels; a prior, not data for this mapping):** `problems/attention_decode/NOTES.md:1555-1563` (R8-1): a lazy rescale that removes 34 FMUL + 2 MUFU per warp-tile moved fB16 s33 from 180.4 to 179.1 us (-0.7%) and
  fB32 s16 from 341.1 to 337.9 us (-0.9%); `NOTES.md:700,779-787` (R11): the vote-based DR/LZ/LZW variants were 2-3% slower (consumer latency-bound, the vote serialises max and exp). Grouping removes about half that work per tile
  (NB=2: 18 FMUL + 1 MUFU per tile, SASS delta), so the prior predicts NEUTRAL (< 2%). The experiment is built to be able to contradict it: here the removed work also takes out an mma -> rescale -> mma dependency that lazy skipping removes only when it fires.
- **Mapping:** NB = n8 query blocks per warp (queries per warp = 8 NB); 8 warps per CTA; query group QG = 8 (NB 1) or 64 (NB 2, 4, 8: 4, 2, 1 warps per group; the other warps of the CTA read identical data).
  Score ring = 2 tiles (`4*QG*64 B` each: 2048 B at Q8, 16384 B at Q64, plus 288-B-stride padding) and V ring = 2 tiles; the loops cycle them, so timing is smem/ALU/tensor, not HBM.
- **Shapes (timing):** `short` = 256 independent fresh 2-tile sequences per warp (adversarial: first-update boundary, state init and the BF16(u/l) epilogue every 2 tiles), `long` = one 1024-tile steady loop.
  Fresh state means a generic update with m = -inf (alpha = 0) in both arms; a peeled first tile would remove the same one rescale from each side.

## Correctness and the error bound (written before data; same function on CPU and GPU: `xp2_ref.py`)
Independent reference: FP64 softmax(S)V over exactly the keys the kernel consumed (V as BF16 values), per query. The check per output element is
`|out - ref| <= tau(K) * cond`, `cond = sum p|V| / sum p` (>= |ref|, so cancellation cases are judged against the scale of the terms, not against a near-zero result), exact 0 where cond = 0.
`tau(K) = 2^-8 + 2^-16 + 4K*2^-24 + (K/64)*2^-20`: 2^-9 BF16 rounding of every p fed to PV, 2^-9 final BF16 rounding of u/l, 2^-16 ex2.approx + exponent-argument rounding,
4K 2^-24 FP32 accumulation of u and l over K keys (tensor-core accumulation granted 4x the RN unit roundoff), (K/64) 2^-20 for alpha error compounded over at most K/64 rescales.
Also required: all outputs finite and exactly BF16-representable; all CTAs and equal-group warps bitwise equal (same inputs, no atomics: a race or bad index shows here); a per-thread checksum
over reps == reps x its final output bits (every rep produced the same result); kernel identity stamp (NB, G, TAG) written by the kernel == the arm requested; G1 and G2 within 2 tau of each other.
Scenarios (per arm, QG 8/64, two launch chains each with the running state carried through global memory between launches): `equal` maxima (every tile max = 3.0 at differing keys),
`contrast` (tile maxima 20-30 apart, direction flipping), `outlier` (+70 and +85 single keys, -300 floors), `cancel` (V rows +x/-x, equal scores: output ~ 0 against cond ~ 1), `extreme` (+-1000 jumps:
alpha = 0, flushed p), `random`. Chain A = 8 launches x 2 tiles (K = 1024, so a dropped tile is a 1/16 effect, caught); chain B = nt 3,1,2,5 (odd tails, K = 704).
The timed graphs are checked too, through the executed route: `short` (K = 128, tight) and `long` (K = 65,536, tau = 0.0195: a loose sanity bound only; the tile-drop sensitivity lives in the chains, not here).
**Limits, stated:** the bound is a mathematical worst case and says nothing about summation-bit equality (the arms differ in summation order and in the scale at which P is rounded, by design:
CPU model: 0.95% of BF16 output elements differ between the arms, max |G1-G2|/cond = 5.7e-3 against the 2 tau bound 8.4e-3). This microbench does NOT replace the official attention/decode checks.

## CPU proofs done before any hardware data (`python3 -I xp2_ref.py --selftest`, MEASURED on CPU; also in `test_xp2_local.py`)
1. FP64 identity: online softmax with grouping 1 and 2 == exact softmax, worst err/cond 2.8e-15 over every scenario.
2. PTX fragment layouts (`mma.m16n8k16` A/B/C, `ldmatrix.x4.trans`) as the kernel addresses them: A = V^T fragments exact for all 16 (kb, mt) tiles; mma model == dense matmul; shuffle routing of alpha to the C-layout owners checked.
3. A lane-by-lane numpy model of both arms (same structure as the kernel, BF16 P, float32 state) meets the bound on 96 cases (NB 1,2,4,8 x G1,G2 x 6 scenarios x 2 chains): max err/(tau cond) = 0.94 (<= 1 required; the dominant-key `random` and `outlier` cases sit near the worst case by construction, so the bound is tight, not vacuous).
4. Teeth: six injected bugs (drop tile 2, swap the alpha routing, skip the rescale, skip the l quad-reduction, stale max, missing p2 in l) are each caught by the same check.
5. Driver plumbing on a CPU mock rig (state chain, stamp, invariants, checksum map, bound, arm agreement): clean run passes, injected bug is reported.
Model != hardware (ex2.approx, tensor-core accumulation, real ldmatrix): the H200 `warm` process is the first place the kernel indexing is executed; a layout bug is a fail-stop INVALID there, costs minutes, never a verdict.

## Static compile evidence (STATIC; sm_90a, compile only; nvcc 13.0.88 = judge toolchain, 13.4 gives the same registers and spills for NB 1-4, NB 8 G2 spill 4928 B instead of 4916 B)
| NB | timed build (MINB=2, 128-reg cap) G1 / G2 regs, spill B | natural build (MINB=1) G1 / G2 regs, spill B | SASS equality of LDS/LDSM/HMMA/LDG/STG/STS/BAR | config class |
|---|---|---|---|---|
| 1 (Q8, 1 warp) | 97 / 113, 0 / 0 | 97 / 113, 0 / 0 | equal | ISOLATED |
| 2 (Q64, 4 warps) | 128 / 128, 0 / 0 | 178 / 231, 0 / 0 | equal | ISOLATED |
| 4 (Q64, 2 warps) | 128 / 128, 152 / 584 | 255 / 255, 12 / 0 | STG differs | CONFOUNDED, informational |
| 8 (Q64, 1 warp) | 128 / 128, 4276 / 4916 | 255 / 255, 348 / 804 | LDS differs (rematerialised loads) | CONFOUNDED, informational |
So the register cost of the pair grouping is already visible without any timing: +16 regs (NB1), +53 natural regs (NB2) and 3.8x (NB4) / 1.15x (NB8) the spill bytes. Whether that cost exceeds the removed work is exactly the timed question. NB 4 and 8 are measured and reported but
excluded from the verdict because their SASS loads/stores differ between arms (a memory-transaction change would be smuggled into the grouping); they are the "register layout fails" evidence, not a closure of the idea.

## Controls and order
- **A/A:** every arm has a byte-identical renamed twin (own symbol, own graph, SASS histogram asserted equal). Each (block, cell, grouping): median(twin/control) within 1 +- 0.015, else INVALID.
- **Order:** two blocks in FRESH processes; each round times all 4 arms of a cell once (G1, G1 twin, G2, G2 twin), rotated by (round + block) mod 4 and reversed every 4th rotation, so every arm sits in every position equally often; 200 rounds per cell and block, 3 discarded warm rounds. Ratios are paired by round.
- **Timing:** judge-style cold L2 (256 MB reduction right before each replay), one CUDA-graph replay, event-timed, net of the empty-graph replay overhead; unprofiled. Separate **nsys pass** (own process, `--cuda-graph-trace=node`, ALL 16 arms interleaved, 6 reps, both shapes) feeds the per-op table (execution, wait before/after, flush); never a timing source for the verdict.
- **Clock:** root locks and reads back the supported pair BEFORE the job (clock_gate.sh, never CLOCK_GROUPS with 1980); each timing block has its own P4 100 ms nvidia-smi log, `p4_validity.py` must say VALID (constant SM/mem clock, no slowdown bit); the job also records `hw_receipt`. Floors use the P4 SM clock.
- **Fail-stop:** md5 pins (prereg, scorer, runner, kernel, ref, util, job); fresh results dir (refuses non-empty); warm-up process after a VM restart; loaded-binary checks (`XP2_MINB` of the .so, per-arm NB/G/TAG identity from arm_info AND the kernel's own stamp, SASS of the loaded .so); 132 SMs; static gates; per-arm numerics in the warm process and again in each timing process; any rc != 0, missing file, count mismatch, non-finite or non-positive sample = INVALID, exit 3. Nothing is re-rolled; thresholds are not changed after data.

## Verdict rule (fixed here; thresholds live once in `xp2_analyze.py`)
Per (NB, shape, block): paired ratio r = t(G1)/t(G2) per round (r > 1: grouping 2 faster), bootstrap 95% CI of the median (fixed seed). Class: GAIN if CI low > 1.02; LOSS if CI high < 0.98; NEUTRAL otherwise (2% = the attention noise band).
A cell is GAIN/LOSS/NEUTRAL only if both blocks agree, else MIXED. Only ISOLATED NB (1, 2) x {short, long} = 4 cells decide.
- `PAIR_GAIN`: >= 1 GAIN cell and no LOSS cell. `PAIR_LOSS`: >= 1 LOSS and no GAIN. `PAIR_MIXED`: both. `PAIR_INCONCLUSIVE`: no GAIN/LOSS but >= 1 MIXED cell. `PAIR_NEUTRAL`: all four NEUTRAL. Anything violating a gate: `INVALID`.
- Also INVALID: any median below the MUFU/tensor peak floor (faster than the hardware can issue), A/A outside 1.5%, P4 not VALID, the two blocks loaded different .so files.
- Consequence: GAIN = mechanism evidence only (isolated win); next step is an integration design into a real attention consumer (QK interleaved, wgmma), reviewed before any build, plus the official gates. LOSS / NEUTRAL closes THIS mapping (mma.sync swap-AB,
  warp per 8NB queries, 2-tile ring, 128-register cap), never the idea (register layout, wgmma accumulator-in-registers variants, or a lazy/conditional rescale remain open). Cells with spills (NB 4, 8) can only say "the register layout costs".
- Reported, not decided by: per-op table (kernel us, ns per pair round, MUFU/tensor floors CLAIMED, x floor, time moved G1-G2 vs the removed static work at 4 issue/clk/SM = 'realised'), the A/A of the ratio, regs/spill, the lane figures (`nsys_lanes.svg` measured; `xp2_pipes.svg` inferred floors, labelled).

## What this does NOT show (do not over-read)
QK/PV interleaving, wgmma, the real producer/consumer warp specialisation, TMA/cp.async waits and masking are absent; a gain here is a consumer-ALU/critical-path result for this mapping, and a loss here does not bound a wgmma implementation.
Single H200 specimen, flat locked clock, not the judge node. Floors and the removable-issue figure are CLAIMED / STATIC, not measured stall reasons. No ncu/PC-sample number is used as time.

## Serving legality (carried from the idea)
Every key and value is consumed; P rounded to BF16 for PV and l accumulated in FP32 in BOTH arms; the output is explicitly `BF16(u/l)` (division, not a reciprocal-multiply trick); softmax normalisation is NOT cancelled against any RMSNorm and no key is skipped.
No Q rounding is involved (QK is out of scope). Nothing here changes summation bits relative to SGLang; the numerical comparison of an integrated version would need the full gates.

## Run (root; one H200 job, no keepalive, expected 8-10 min warm, honest cap 20 min)
Inner timeouts: build 2 x 300 s, warm 480 s, static 120 s, B1/B2 480 s each, nsys 300 + 120 + 60 s. Queue timeout 25m covers warm-up + run + analysis.
```
bash h200/remote_dev.sh queue okc-h200 --label xp2-softmax-pair --timeout 25m -- env OUT=h200/results/xp2_softmax_pair_attempt1 bash dev/research/h200_explore_2026-10-31/xp2_softmax_pair/xp2_job.sh
# local preflight, CPU only: OKC_NOLOCK=1 dev/gpurun bash dev/research/h200_explore_2026-10-31/xp2_softmax_pair/preflight_local.sh
```
Last line of the log: `XP2 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID. Seal: `(cd <xp2 dir> && md5sum XP2_PREREG.md xp2_*.py xp2_kernels.cu xp2_job.sh preflight_local.sh test_xp2_local.py > MD5SUMS)` after the last review edit; any edit re-seals and invalidates old pins.

## Pins
nvcc: system 13.4.92 (box: whatever `nvcc --version` there prints, recorded in `build_pins_minb*.json`); judge toolchain 13.0.88 (`dev/tools/nvcc13`, preflight only). Scoped copies in `xp2_util.py` of `common/xp_common.py` md5 `46dbd63a55e91db538564d9d91326c33` and `common/sass_hist.py` md5 `d8e9e0df9aa8f441d55416713e426db5` (read 2026-10-31; XP2 imports nothing from `common/`).
`dev/research/timing_table/tools/p4_validity.py` is used as is (read-only, reviewed).
