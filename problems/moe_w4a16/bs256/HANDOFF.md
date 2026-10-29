# MoE bs256 compute-path lane (Opus #1). HANDOFF

Started 2026-10-29 03:41 UTC (orchestrator: scope why WGS bs256 / bs128 run below stream rate; build ONE candidate if
a cause is fixable). Base `rebase/cand_vj_hard5.py` md5 b5569bc7. Independent of unitready TG (WGS only vs WS only:
they stack). Lab files only. No okc check without the orchestrator's go. Git read-only. Compiles: ≤ 3 PARALLEL through the global slots (clarified 10-29).

## Scope: where bs256's +41.8 µs over the stream line goes (judge 222.46 µs vs 8.6 + 701.8 MB / 4.08 TB/s = 180.6)

| cause | µs at bs256 | label | evidence |
|---|---|---|---|
| N-dependent stage cost: tensor work adds to, rather than overlaps, the stage time | ~27 (+16 % stage cost; bs128 ~13, +7.7 %; bs32 +1 %) | ESTIMATED from MEASURED | judge-like routing (60 CPU draws) × the box-fitted WGS cost tables CA {112 … 207} / CB {100 … 174} |
| split experts (> 64 tokens = 2+ WGS jobs) re-stream their weights | ~8–10 (bs128 ~2.7) | MEASURED bytes, ESTIMATED µs | ncu over-read 1.06× = +40 MB at bs256, 1.01× at bs128 (ROOFLINE_moe_attn §3.2); routing sim 1.22 extra chunks ≈ 34 MB |
| final pass | ~5.5 above small shapes (6.6 median vs 1.0 at T32) | MEASURED (decode 0415 stamps, T256) | 2 tokens per CTA (256 / 132), two dependent L2 rounds per token |
| B-end tail before the grid barrier | 4.9–7.0 (max − mean) | MEASURED (decode 0415, T256) | idea 3; mostly systematic per CTA |
| route | ~1 above T32 (3.1 vs 2.0) | MEASURED (decode stamps) | — |

Notes on the largest item, the N-dependent stage cost:
- **What the tables show.** The CA slope (≈ 13.6 per n-tile, of 112) equals the tensor time of one extra n-tile per stage: 256 cycles of the SM's 4 tensor cores vs 2,180 cycles of DRAM share. So per stage, heavy-N tensor work is serialized, not hidden. ncu agrees: tensor active 24.1 % of 206 µs = 49.6 µs, vs 34.9 µs of ideal FLOP time. The stalls are not_selected 1.26 / gmma 0.86 / math_pipe_throttle 0.82, i.e. issue-bound.
- **Why there is no build for it today.** Fixing it needs register / pipeline work: deeper RS-wgmma buffering, ping-pong consumer warpgroups, or setmaxnreg. None of it can run locally (sm_120 has no wgmma), so it cannot be validated within this lane's limits.

## Candidates (generator `make_l2r.py` [es], md5 41e7b3e3)

### L2R: `cand_l2r.py`, md5 9a8639b1

- **Change:**
  - The WGS weight producer loads a stage with EVICT_LAST (0x14F0…) when the job's next job is the same expert, i.e. a non-last chunk of a split expert.
  - Every other stage keeps hard5's EVICT_FIRST (0x12F0…). This applies to phase A (w13) and phase B (w2).
  - The policy and a dependency term are computed once per job change.
  - It is a cache-policy operand only; nothing computed changes. `OKC_L2R=0` restores hard5's producer.
- **Ceiling (ESTIMATED):** bs256 ≈ 34 MB → ≤ 8.3 µs (3.7 %), bs128 ≈ 11 MB → ≤ 2.7 µs (1.5 %). Together ≤ +0.85 % geomean.
  - The EVICT_LAST set at bs256 is ~15 MB of w13 (1 split expert typical), which fits the 50 MB L2.
  - Skewed nearby shapes reach 44–55 MB, so reuse there is partial.
- **Preflight vs hard5: PASS.**
  - TINY / TINY2 / MID / fallback identical. WGS regs 96, 0 spills, lda 64 = hard5's.
  - **war 3 → 2.** hard5's WGS war is 2 consumer weight-slot releases (@26c70, @48120, a scales LDS.64 in flight, the 13.0 read-only fence emits nothing) plus 1 weight-producer expect_tx with an S.jE load in flight.
  - L2R folds `(ej ^ en) & p.zero` into the expect_tx arrive's address (the np2w data-dependency pattern), which removes the producer site. The 2 consumer sites are byte-identical in place.
- **History (3 iterations, MEASURED):**
  - v1, policy before the arrive: war 6 (2 producer + a perturbed consumer site).
  - v2, dummy asm inputs: no effect, because ptxas drops unused operands.
  - v3, the dependency computed per stage: war 4. The producer site was gone, but ptxas rescheduled one consumer instance (@20df0, 2 loads in flight).
  - v4, the dependency computed per job change: war 2.
  - **Lesson:** a producer-only change can move consumer-release scheduling, and the 13.0 read-only fence gives no protection. Always re-run preflight war on WGS edits.
- **localwarm:** judge-image build OK (4 modules, `UR_WARM_OK`). The box is not RUNNING, so it is cached locally.
- **Local correctness:** not possible. The changed code exists only in the WGS build (wgmma, sm_90a); the local GPU is sm_120. The box smoke covers it.

### L2R+ES: `cand_l2r_es.py`, md5 302764f7

- **Change, L2R plus:**
  - The weight-producer warp starts streaming as soon as this CTA's stage ranges exist (`barrier.sync 8, 64` with the x producer, which arrives after `wgs_ranges` and a `fence.cta`).
  - Before, it waited for the CTA-wide join (barrier 2), which also waits for the consumers' x gather. Barrier 2 now counts NT + 32.
  - **Why it is safe:** the weights do not depend on the gather; the ring smem is untouched before the phases; and the routing tables reach the weight producer through bar 7 → x producer → `fence.cta` + bar 8 (cumulative).
- **Risk (hard5's own comment):** the gather ran before the producers so its x reads would not queue behind 132 × 3 weight stages (~14 MB). The A/B decides. ESTIMATED ≤ 0.5–1 µs at bs32 / 128 / 256, sign unknown.
- **Preflight vs hard5: WARN only for MEMBAR 113 → 114**, the deliberate `fence.cta`. war 2 (same 2 consumer sites), BAR 61 → 62, regs 96, 0 spills. localwarm OK.
- **Attribution:** ES alone ≈ (l2r_es vs hard5) − (l2r vs hard5).

## Box jobs (h200/next_window/queue.txt, end)

- `opus-b256-warm` (cpu)
- `opus-b256-smoke` (s): reference + max |cand − hard5| at bs 32 / 33 / 64 / 128 / 192 / 256 / 257 / 300 and skewed bs 128 / 256, with each case's split-chunk count.
- `opus-b256-ab` (x): `vj_ab run moe`, 6 blocks + A/A vs hard5, then abstat v2.1.
- `opus-b256es-warm` (cpu), `opus-b256es-smoke` (s), `opus-b256es-ab` (x): the same for cand_l2r_es.py.

Note on the ~2 µs route / ramp, ESTIMATED, not built:
- **Standalone:** PDL weight prefetch does not apply. kernel_fn is one moe_fused launch with no predecessor, and PDL is off.
- **The cheap WGS item:** start the weight producer's first TMAs right after `wgs_ranges` (the x-producer warp) instead of after `WS_JOIN`, which also waits for the x gather.
  - ≤ 0.5–1 µs at bs32 / 128 / 256. It needs a barrier split (WS_JOIN counts all 576 threads), so it can only be validated on the box.

## Next bs256 lever, NOT built (no local wgmma): the ~27 µs N-dependent stage cost

**What is known (MEASURED inputs, ESTIMATED reading):**
- The fitted WGS stage costs grow by ≈ 13.6 / 112 per extra n-tile. That equals the tensor time of one extra n-tile per stage: 256 tensor-core cycles per SM vs ~2,180 cycles of the SM's DRAM share.
- So at large N the tensor work adds to the stage instead of hiding under the stream.
- ncu at bs256 (hard3, box):
  - tensor active 24.1 % of 206 µs = 49.6 µs, vs 34.9 µs of ideal FLOP time (small-N wgmma inefficiency on top);
  - SM busy 58 %, 1 CTA / SM (227 KB smem, 576 threads, 96 regs);
  - stalls not_selected 1.26, long_scoreboard 1.08, gmma 0.86, math_pipe_throttle 0.82, i.e. issue-bound.
- Per k16 step and per thread, the consumer runs DQ7 + PRMT/IMAD scale + 4 HMUL2 ≈ 15 instructions, plus a wgmma every step.
- Each commit group of GS = 2 steps ends in `wgmma.wait_group 1`.
  - So a warpgroup can dequantize only one group ahead of its own oldest wgmma.
  - At N = 64 the 4 warpgroups' wgmmas queue on the shared tensor cores (32 cycles each), and a warpgroup's wait sees the other three's queue.

**Box probe (one job, ~15 min, debug-free):**
1. **Inputs:** synthetic routings where every local job has the same N, for N = 8 / 16 / 32 / 64 (for example 24 experts × N tokens: bs = 3N with 8 distinct local experts per token, or hand-built topk_ids as in unitready/local_check.custom).
   Expert count fixed at 24, so the bytes are fixed and only N varies.
2. **Arms** per N, cold-L2 graph replay, 20 reps, interleaved:
   - (a) hard5;
   - (b) `-DOKC_WGSX=1`, no wgmma: dequant + stream only;
   - (c) a no-dequant arm: the wgmma fed with codes reinterpreted as bf16 (new dev macro, e.g. `OKC_WGSNODQ`), i.e. stream + tensor;
   - (d) `-DOKC_WGSX=2`, phases skipped: the fixed cost.
3. **Read-out:**
   - per-stage µs = (t − t_d) / stages per CTA;
   - the slopes of (a), (b), (c) vs N;
   - the overlap fraction = (t_a − max(t_b, t_c)) / min(t_b − t_d, t_c − t_d).
   - Plus ncu (`--set fast`, tensor %, issue-slot %, stall mix) on (a) at N = 8 and N = 64.
4. **Decision table:**
   - If (b) is already ≥ the stream at N = 8, the dequant ALU is the limit → cheaper dequant or a 2-CTA / SM split.
   - If (a) − (b) ≈ the tensor time, MMA and ALU serialize → deeper pipelining:
     - `wait_group 2` with triple-buffered `af`;
     - GS = 4 with `setmaxnreg` (producer warps 40 → consumers 112: (65536 − 64·40)/512 = 123);
     - or CUTLASS-style ping-pong of consumer warpgroup pairs on named barriers.
   - If (c) ≫ the ideal tensor time, the small-N wgmma itself is the cost → token-major (SS) staging of the dequantized tile for N ≥ 32.

Ceiling if fully hidden: ~27 µs at bs256 (12 %), ~13 µs at bs128 → ≈ +3 % geomean. That is the biggest single bs256 item.


## Tensor-issue probe: BUILT and queued (2026-10-29 04:15 UTC)

**Files** (`probe/`; the dev macros live only here):
- `make_probe.py` → `probe_h5.py` md5 0d9f606a (hard5 + dormant `OKC_PRB`).
  - Preflight vs hard5: PASS, `identical_device_code` True (all 10 kernels).
  - localwarm built and pushed the 5 WGS arms to the box cache.
- `probe_common.py`: arms and cases. `probe_run.py`: timing. `probe_ncu.py` + `probe_jobs.sh ncu`: counters. `warm_probe.py`.

**Arms** (WGS main build):
- `base` = hard5.
- `stream` = `OKC_WGSX=1`: no wgmma, and the dequant becomes dead code, so stream + loads + syncs only. hard5's `OKC_WGSX=2` "phases skipped" was never implemented.
- `alu` = `OKC_PRB=1`: no wgmma; the dequant is kept alive by 2 XOR folds per k16 step into a sink, stored only if p.dbg is set.
- `mma` = `OKC_PRB=2`: the raw code / scale words go to the wgmma; no DQ7 / scale / HMUL2.
- `skip` = `OKC_PRB=3`: both producers return after their join and the consumers skip `wgs_phase`. This is route + gather + barrier + final.

**Cases:**
- 24 local experts × N tokens, N = 8 / 16 / 32 / 64 (bs = 3N; token group g → experts 8g … 8g+7; one job per expert; bytes fixed at 24 experts).
- Judge-like bs128 / bs256 (generate_input seed 4242 + bs).
- Cold-L2 graph replays, 5 arms interleaved with a rotating order, 20 rounds. The base output is reference-checked.

**Read-out** (`probe/results/probe_run.json` plus a printed table):
- per-arm medians and IQR;
- per-stage cost = (t − t_skip) / stages per CTA;
- excess over stream for alu / mma / base;
- overlap fraction f = (alu_ex + mma_ex − base_ex) / min(alu_ex, mma_ex): 1 = perfect overlap, 0 = fully serialized;
- ideal tensor µs.

**ncu** (separate line): base at N = 8 / 64, then alu / mma / stream at N = 64, plain launch (coop off, grid = SMs). Metrics: tensor %, issue %, ALU / FMA pipe %, stall mix.

**Box jobs:**
- 0527 `opus-b256-probe` (x, 25 m) and 0528 `opus-b256-probe-ncu` (x, 20 m), queued directly with remote_dev at 04:15Z.
- The batch had been flushed at 04:11Z, so they sit after 0526 nw-kernelmap (90 m) unless it is reordered.

## Decision table: probe outcome → next build (bs256 / bs128; read on the N = 64 and judge-like bs256 rows)

| outcome (probe) | reading | next build | concrete steps | expected (ESTIMATED) |
|---|---|---|---|---|
| **B: serialized.** base_ex ≈ alu_ex + mma_ex (f < 0.3), alu_ex and mma_ex both > 2 µs at N = 64 | dequant and wgmma do not overlap: the GS = 2 / 2-buffer `wait_group 1` pipeline is too shallow | **PIPE4**: GS = 1 with 4 register buffers and `wait_group 3` (3 k16 steps in flight instead of 2), same `af` register count (16) | in `wgs_seg` (hard5 l. 3053–3142): ① `-DOKC_WGSGS=1` (an existing, compiling knob; MP1 used GS1); ② `uint32_t af[2][GS][4]` → `af[4][GS][4]`, every `af[ci & 1]` → `af[ci & 3]` (16 groups per stage ≡ 0 mod 4, so buffers stay consistent across stages); ③ `wg_wait<1>()` → `wg_wait<3>()`; ④ the x-slot release `if (ci == 0) { if (prev >= 0) … BX_E + prev }` → `ci == 2` (with wait 3 the previous stage's last group retires at ci = 2); ⑤ end `wg_wait<0>()` unchanged; ⑥ preflight: regs ≤ 112, 0 spills, war ≤ 3, and grep the ptxas log for C7510–C7515 (wgmma serialization) | up to f → 1: ≈ min(alu_ex, mma_ex) at bs256 (probe gives it), ceiling ~27 µs |
| B, but PIPE4 shows C751x or spills | registers | **PIPE3b**: GS = 2, `af[4]`, `wait_group 2` (32 regs of af) only if ptxas fits 112; else **ping-pong**: named barriers (ids 9 / 10) so WG pairs {0, 2} / {1, 3} alternate dequant and wgmma issue (the CUTLASS mixed-input pattern) | ping-pong: per stage, WG pair A dequantizes its group while pair B's wgmma group runs; `bar.sync 9 + pair, 256` handshake per group; no new smem | as B |
| **A: ALU-bound.** alu_ex > 2 µs already at N = 8 and ≈ base_ex at all N; mma_ex small | the dequant issue rate (≈ 15 instr / k16 / thread) is the limit with 1 CTA / SM | no cheap build. Research item: trim the per-k16 dequant (HMUL2 scale fold) or 2 CTAs / SM (needs a 128-thread producer warpgroup + setmaxnreg; big) | not in the push window | — |
| **C: tensor-bound.** mma_ex ≈ base_ex at N ≥ 32, alu_ex ≈ 0; ncu tensor ≥ 80 % during the phases | small-N RS-wgmma at full tensor rate; nothing left to overlap | heavy / light interleave in the stream-K order: alternate units of the highest-N and lowest-N jobs inside each CTA's range so heavy tensor stages overlap light stream stages | `wgs_stage_at` / job order: sort jobs by n-tiles, then interleave per unit (cost prefix unchanged per job) | small: the ring is only 3 stages deep vs 16-stage units |
| **D: stream-bound.** base ≈ stream at every N (base_ex < 2 µs) | the ~27 µs estimate is wrong; the bs256 excess sits elsewhere | final pass (2 tokens per CTA, two dependent L2 rounds: overlap the CTA's 2 tokens) and the B tail (idea 3) | final: issue both tokens' pass-1 loads before either reduction (`OKC_WGSFINSS` path, l. ~3600) | ≤ 3 µs bs256 |

The judge-like bs256 row decides how much of each outcome reaches the score: gain ≈ (base − stream) − max(alu − stream, mma − stream).

## Probe readout (MEASURED, box 0527 / 0528, 04:20Z; numbers from the job logs; the JSON / CSV did not persist on the box: write outputs under h200/results next time)

| case (graph replay, cold L2, 20 rounds) | jobs | npad mean / max | skip | stream | alu | mma | base | base − stream | alu − stream | mma − stream | overlap f |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N8 (24 × 8, bs24) | 24 | 8 / 8 | 19.4 | 189.6 | 195.3 | 193.2 | 196.7 | 7.1 | 5.7 | 3.6 | 0.61 |
| N16 (bs48) | 24 | 16 / 16 | 21.5 | 193.3 | 201.7 | 197.1 | 207.0 | 13.7 | 8.3 | 3.8 | −0.41 |
| N32 (bs96) | 24 | 32 / 32 | 25.8 | 205.7 | 214.4 | 213.7 | 235.5 | 29.8 | 8.7 | 7.9 | −1.66 |
| N64 (bs192) | 24 | 64 / 64 | 46.2 | 244.1 | 251.7 | 283.5 | 320.7 | 76.6 | 7.6 | 39.4 | −3.91 |
| judge-like bs128 (seed 4370) | 23 | 10 / 56 | 14.6 | 181.1 | 186.4 | 184.0 | 188.0 | 7.0 | 5.3 | 3.0 | 0.44 |
| judge-like bs256 (seed 4498) | 28 | 15 / 40 | 19.4 | 219.2 | 229.3 | 224.7 | 231.1 | 11.9 | 10.0 | 5.5 | 0.66 |

ncu (plain launch), N64:

| arm | duration (µs) | tensor % | issue % | ALU % | DRAM % |
|---|---|---|---|---|---|
| base | 320 | 56 | 43 | 33 | 49 |
| mma | 282 | 63 | 28 | — | 55 |
| alu | 244 | — | 52 | 50 | 64 |
| stream | 236 | — | 13 | — | 67 |

Base N8: 186 µs, tensor 12 %, issue 65 %, ALU 52 %, DRAM 77 %. The stream arm's top stall is long_scoreboard 19.

**Reading:**
1. **At judge-like routing the compute excess is small.** bs256 base − stream = 11.9 µs, of which the dequant alone accounts for 10.0. Overlap f = 0.66, so the MMA / dequant interaction costs only ≈ 1.9 µs. bs128: 7.0 µs (alu 5.3).
2. **The super-additive dequant + MMA cost is real but needs N ≥ 32 jobs.** At N32 it is 29.8 vs 16.6, at N64 76.6 vs 47.0: base's tensor % drops below the mma arm's, and DRAM falls to 49 %. The judge's bs128 / 256 have few such jobs (npad mean 10–15), but the skewed / hot-expert nearby shapes do.
3. **How the 41.8 µs bs256 gap vs the stream line (8.6 + B / 4.08) decomposes** (ESTIMATED from the bs256 row, scaled to the judge's 702 MB):
   - fixed / serial part (skip arm 19.4 vs 8.6): ≈ +11 µs. It is route + x gather + grid barrier + final; the skip arm reads a cold ybuf in the final, so this is an upper bound.
   - stream-only rate 3.87 TB/s vs 4.08: ≈ +9 µs. The ring is 3 × 36 KB per SM; the stream arm's top stall is long_scoreboard 19.
   - dequant not hidden: ≈ +10 µs.
   - MMA interaction: ≈ +2 µs.
   - split-expert re-reads at the judge's mean 1.2 extra chunks: ≈ +8 µs. Seed 4242 + bs has NONE, so neither the probe nor any vj_ab A/B sees them.
   - Sum ≈ 40 µs.
4. **The decision table's outcome is mixed A (dequant ≈ 10 µs) + small B (≈ 2 µs) at judge routing.**
   - PIPE4 (B) is worth ≈ 2 µs at bs256: ≤ +0.15 % geomean (ESTIMATED). It protects the skewed nearby shapes (up to ~30 µs at N64) but is not a score lever.
   - A has no cheap build.

**Next bs256 / bs128 step (ESTIMATED):**
- (1) **Re-measure L2R on routings WITH split experts** (built, smoke-clean). vj_ab's fixed seed 4242 + bs has none, so 0522's NOISE is uninformative. Ceiling at the judge's mean routing: bs256 ≤ 3.5 %, bs128 ≤ 1.5 %, i.e. ≤ +0.85 % geomean. It needs a multi-seed A/B; vj_ab has no seed knob.
- (2) **The final pass at bs256:** 2 tokens per CTA, each two dependent L2 rounds, ~6.6 µs (decode stamps). Issuing both tokens' pass-1 loads together → ≈ −3 µs at bs256, ≈ +0.2 % geomean.
- (3) PIPE4 only for the nearby-shape safety.

## 2026-10-29 04:30–04:50 UTC

- **vj_ab seed knob** (orchestrator's OK; dev/tools/vj_ab.py md5 7b41ca1e → 1b5f45a7):
  - `AB_SEED_BASE` / `AB_SEEDS` (judge preset + `bs:seed`); `_meta.seeds`; unset = byte-identical. Infra KB entry added.
  - **Routing for a seed is GPU-dependent:** seed 4498 at bs256 gives 28 experts / 0 splits on the H200 but 27 / 1 on the RTX 5070 Ti.
  - So `find_split_seeds.py` picks split seeds on the box. The job is `jobs.sh abseeds` (AB_SEEDS=judge + 2 split seeds at bs128 and 2 at bs256), JSON under h200/results/opus_b256.
- **Queued `opus-b256-l2r-seeds`:** the L2R multi-seed A/B, 6 blocks + A/A vs hard5.
- **FIN2 (two tokens per CTA together): REJECTED at preflight.** WGS spills 0 → 4 and war 3 → 4; two tokens' predicated route loads do not fit 96 regs.
- **FINC (cand_finc.py md5 a65f927c, `make_fin2.py c`):** the final pass keeps the pass-1 values of the token's first two local routes in registers.
  - Preflight PASS, war = hard5's sites. Bit-identical.
  - It helps every WGS shape (one L2 round trip per token).
  - ESTIMATED −0.5…−1 µs per token: bs256 ≈ −1–2 µs, bs32 / 128 ≈ −0.5–1 µs, i.e. ≈ +0.1–0.3 % geomean.
- **PIPE4: not built (orchestrator).** It is nearby-shape protection only: skewed / hot-expert shapes with ≥ 32-token jobs pay up to ~30 µs at N64 (probe). The build steps stay in the decision table above.

## 2026-10-29 05:00 UTC: verdicts (MEASURED, box)

- **L2R, multi-seed A/B 0539** (vj_ab AB_SEEDS = judge + split seeds 128:135001, 128:135005, 256:263003, 256:263005, found on the H200): **REAL LOSS 1.0026 [1.0011, 1.0041]**.
  - Split routings: bs128.s135001 1.0084, bs128.s135005 1.0108, bs256.s263005 1.0102 REAL LOSS; bs256.s263003 1.0021 noise.
  - Judge seeds: noise.
  - **REJECTED.** The EVICT_LAST policy on a split expert's weights costs more than its L2 re-read saves.
- **FINC:** smoke 0541 OK, bit-identical. **A/B 0542 REAL LOSS 1.0053**: bs32 1.0180, bs128 1.0122, bs256 1.0103. **REJECTED.**
- **bs256 lane status:** L2R, ES, FIN2 and FINC are all rejected; PIPE4 is parked as nearby-shape protection. No bs256 candidate remains. The bs256 gap is fixed cost + stream rate + dequant (probe readout above).

## 2026-10-29 08:15 UTC: split-expert re-read probe (MEASURED, box 0572; MoE frozen at c1b, measurement only)

| group (extra jobs) | seeds (all 24 experts) | t median µs (each seed) | ncu DRAM read (one seed) |
|---|---|---|---|
| 0 | 910068 / 910074 / 910081 | 207.3 / 209.2 / 202.4 | 688.5 MB |
| 1 | 910050 / 910107 / 910142 | 213.3 / 213.9 / 207.7 | 713.1 MB (+24.6) |
| 3 | 910042 / 910046 / 910065 | 229.7 / 224.1 / 230.5 | 764.1 MB (+75.5) |

- **Slope: 7.41 ± 0.90 µs per extra read.** Least squares over the 9 seeds, timing minus the 24-expert stream term.
- **The bytes say DRAM:** ≈ 25.2 MB per re-read reaches DRAM (of 27.6 MB modeled); L2 hit rate 19–21 %; DRAM throughput 69 % flat.
  - 25.2 MB at the kernel's effective ~3.4 TB/s ≈ 7.4 µs, which matches the timing slope.
  - So the 64-token jobs' extra MMA work is hidden; the bytes are the cost.
- Caveat: the cost-table model also grows +2.8 % / +12.7 % for the 1- / 3-extra groups (hot experts = 8-n-tile jobs). The flat DRAM % and the byte match say the time follows the bytes.
- **Judge relevance:** bs256 CPU sim ≈ 1.41 extra reads per call (≈ 10 µs, 4.7 % of bs256, ≈ +0.8 % geomean if removed). The judge's bs256 case seed has 3 (≈ 22 µs).
- **A fix must avoid the second DRAM read** (L2R's EVICT_LAST hold lost):
  - process all chunks of a hot expert in one weight pass (N = 128 / 256: register-bound in WGS); or
  - order the stream-K units so a hot expert's chunks read the same unit back-to-back (L2 window).
  - REVISIT after the freeze.
