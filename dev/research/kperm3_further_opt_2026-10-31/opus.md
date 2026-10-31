# KPERM3 further optimization: independent blind lane (Opus 5.5, ultrathink), sealed 2026-10-31

Written 2026-10-31 14:48–15:21 UTC (`date -u`). Lane owns only `opus.md`, `opus.md.md5` and `opus_scratch/`. Blind: I did not read
astra.md / astra_scratch, the KernelLab review file, T3_TASKS, the mailbox, new research reports, aggregators, other lanes or current
experiment planning. I did not ask any agent anything and started no subagents. I did not use git, okc, SSH, a VM or an H200.

## 0. Inputs and drift
- BRIEF.md `d1b5609cb756389f3b4dfdc7819f9bbe`, INPUTS.md5 `dd9f117a334983606f740f95cbeed9b9`. All 6 sealed inputs verified OK at
  14:49 and again at 15:18 UTC. No drift.
- Other sources read (hash, why): KPERM3 base = the fixture's own base `problems/decode_layer/stack/stack10r/cand_stack10rnx3w.py`
  `d9f6ed5e3b1bc4e093e32eff4a319453` (fixture manifest, read by AST only); root/decode `TASK.md` `fd60f5fb…`/`3963fc44…`; root
  `AGENTS.md`; decode `AGENTS.md`; `serving/PORT_PLAN_moe.md` `34172bef…`; KPERM3 receipts (`receipts*/`, `README*.md`, `PREREG_KPERM3*.md`,
  `dev/kb/kperm3_portable_2026-10-31.md` `e9ad71ec…` sections 1–52); `reference.py` `be6f9648…` and `nvfp4.py` `ccb2e4ca…` (the
  SOL and weight-generator definitions).
- **Scope extension, flagged for root:** I also read two measurement inputs beyond the listed sources, both primary raw data and not
  another lane's conclusions. (a) The board file's judge profile `problems/decode_layer/stack/stack10/profiles/cand_stack10.5107ee258b6a4f05.txt`
  `0aec96a2…`, read for moe_fused times. (b) `cand_stack10.py` `1c7a451e…:9292-9306`, read to see which MoE build runs at which T.
- I imported no candidate or fixture. CUDA sources came out by `ast` (`opus_scratch/extract_cu.py`), and Python was never executed
  from them. The four KO fixtures (§4) are generated text, built and checked by AST only.

## 1. Bottom line
1. **On its own axis (consumer instructions), KPERM3 is near its floor.**
   - The stage loop is 336 instructions per thread in the base and 306 in KPERM3 (static SASS, sm_90a, judge nvcc 13.0.88).
   - What is left is mostly irreducible for this encoding. The E2M1 decode is 9 instructions per 8 weights (proved minimal for one word,
     and no 16-instruction decode exists for a two-word pair; exhaustive search). The scale multiply is 4 HMUL2 per k16, the 2-wide
     SIMD minimum. Loads and wgmma are at their minimum too.
   - The remaining overhead (~77/stage: warpgroup sync, descriptors, branches) can be cut by about 9 instructions (−3%), but only once the
     96-register cap is lifted (§3 M1).
2. **The open question is whether consumer instructions are on the critical path at all.**
   - Board-file MoE at the WGS shapes reaches 2.65–3.49 TB/s of logical bytes, 55–73% of the 4.8 TB/s floor (CLAIMED estimate, §2).
   - Consumer issue is about 1224 cycles per SMSP per stage, against 1779–2007 at floor rate and 2445–3639 implied by the measured times.
   - So the consumer is busy but probably not the limiter. That is consistent with the CLAIMED ~0.6% decode for KPERM3.
3. **Highest-value next step: a cheap H200 knockout ladder (§4).** It decides the whole ALU-side family by measurement before anyone
   builds M1, GS4 or more dequant work:
   - Arms remove 0 / 80 / 70 / 151 of 306 stage instructions (MEASURED compile receipts). The control arm's SASS is identical to KPERM3.
   - If removing 49% of the consumer stream does not move moe_fused beyond A/A noise, further KPERM-style consumer work is worth ~0.
   - The companion timeline arm (P2) shows where the 27–45% bandwidth gap actually goes.
4. The one KPERM-enabled byte reduction, **lossless 4/5-bit block-scale compression**, is now ALU-cheap because KPERM3 builds only 4 scale
   pairs per stage. It would save 4.2–5.6% of the WGS byte stream (CLAIMED arithmetic). It is **blocked by the portability rule**:
   judge-generator scales fit only with an escape path, and there are no real-checkpoint statistics. REVISIT; not closed.

## 2. Accounting: floors, time moved, what the consumer costs
Numbers are copied by script from `opus_scratch/sol_invert.out`, `bw_estimates.txt` and the census JSONs.

**Bytes per expert:** 3 × 4096 × 4096 × (0.5 + 1/16) = 28,311,552 B, split into 768 stages of 36,864 B (phase A 32 units ×
16 stages, phase B 16 × 16). Source: `FIXTURE…:7860-7880` comments; `WGS_PIECE 9216` per warpgroup = 8192 code + 1024 scale bytes.

**Distinct local experts.** These come from inverting TASK floors (`reference.speed_of_light_ns`). They are CLAIMED mean targets; the
judge draws vary around them.

| T | distinct experts |
|---|---|
| 16 | ≈7.5 |
| 32 | ≈9.0 |
| 128 | ≈18.4 |
| 256 | ≈21.3 |

`opus_scratch/sol_invert.out`.

**Board-file moe_fused at the WGS shapes** (stack10 `_moe`: T ≤ 16 runs non-WGS builds, T = 32/128/256 run the WGS main build; profile
lines 77, 94, 135, 148, 161, 174):

| shape | time (µs) | logical bandwidth | % of 4.8 TB/s |
|---|---|---|---|
| d32 sliding | 95.6 | 2.65 TB/s | 55% |
| d32 full | 85.6 | 3.00 TB/s | 62% |
| v16 sliding | 149.0 | 3.49 TB/s | 73% |
| v16 full | 157.0 | 3.34 TB/s | 70% |
| v32 sliding | 197.6 | 3.05 TB/s | 64% |
| v32 full | 212.7 | 2.85 TB/s | 59% |

The times are MEASURED; the bandwidths are CLAIMED.
- Profile "GPU time" includes PDL waits.
- Split jobs (>64 tokens per expert) re-read weights, so these are logical-byte figures, not DRAM bytes. DRAM bytes: UNAVAILABLE.

**Stage period at the floor:** 36,864 B × 132 SMs / 4.8 TB/s = 1.014 µs, which is 2007 cycles at 1.98 GHz and 1779 at 1.755 GHz.
The measured times imply 1.39–1.84 µs per stage. That figure is an upper bound because it counts all overhead as streaming.

**Consumer stage-loop census** (MEASURED, static SASS per inline copy, flush and epilogue excluded). Source:
`opus_scratch/census.py`, `census_{base,kp3}_noflush.json`. Values are base → KPERM3:

| class | base | KPERM3 |
|---|---|---|
| total | 335.8 | 306.0 |
| LOP3 | 81.4 | 80.8 |
| SHF | 35.7 | 36.1 |
| PRMT | 16 | 4 |
| IMAD | 51.6 | 37.9 |
| HMUL2 | 64 | 64 |
| LDS | 8 | 5 |
| HGMMA | 15.2 | 15.4 |
| WARPGROUP | 16 | 16 |
| SYNCS | 5.6 | 5.6 |
| BRA | 6.6 | 6.6 |
| uniform-datapath ops | ~26 | ~26 |

- ALU-class 136.5 → 123.8; FMA-class 115.6 → 101.9.
- This agrees with the package's whole-kernel receipt: 24556 → 23423 in the KB; 24624 → 23488 in my device-only TU.

**Consumer time per stage.** 16 consumer warps make 4 warps per SMSP, so 4 × 306 = 1224 issue cycles at IPC 1. The ALU pipe needs
4 × 124 × 2 = 992 cycles (CLAIMED rates: 1 warp-instruction per cycle per SMSP issue; 16-lane INT pipe; CUDA C++ Programming Guide,
throughput table, cc 9.0).
- At realistic IPC 0.7–0.8 that is about 1530–1750 cycles.
- That is 61–69% of a floor-rate stage, but only 34–63% of the stage period implied by measurement.
- Conclusion (CLAIMED): the consumer is not the steady-state limiter today. It becomes co-critical only if the kernel ever streams near
  the floor.

**Where KPERM3's own gain lives.** KPERM3 removes 30 instructions per stage (−9.8%). On the time axis that matters only where the consumer
is on the critical path: stage bursts after a ring drain, phase tails, and the A→B handoff. That is consistent with the upstream CLAIMED
~0.6% decode.
- The cost side is negligible. The gather issues 4 × LDG.32 per 16 B chunk. A warp's 32 lanes load 32 consecutive words (128 B,
  coalesced: `kperm3_woff` is a bijection onto 0..31), there are ≤ a few rows per CTA, and the gather is latency-bound.
- Phase B's permuted K order is free, through the w13 row order.

## 3. Ranked mechanisms
Format per mechanism: mechanism / why possible / evidence / time moved and floor / numerics and portability / MEASURED vs CLAIMED /
cheapest falsifier / tests and limits / next H200 test.

### Rank 0 (gating diagnostic, not a speed mechanism): consumer-criticality knockout ladder (§4 P1)
- **Why first.** Every further consumer-side KPERM idea (M1, GS4, deeper wgmma pipelining, dequant variants) has expected value equal to
  the consumer-critical share of moe_fused time × the fraction of instructions removed. That share is unknown.
- **What the ladder measures.** The time that would move if 26% (ALU), 23% (FMA) or 49% (both) of the stage stream disappeared.
- **Compile receipts (MEASURED):**
  - All arms: 96 registers, no spill, no C7512.
  - Control arm opcode stream md5 `ff3cf5cc8428fac6629d3edc9c5c632e` is identical to KPERM3's.
  - KO_DQ: ALU 124 → 14 per stage. KO_HM: FMA 102 → 36. Both: 306 → 155 instructions per stage (`census_ko_*.json`).
- **Limits.**
  - The KO arms compute wrong values on purpose. Timing only; never a candidate.
  - The first KO_DQ form (aliased A registers) triggered C7512 serialization and was replaced. Every final arm was re-checked with no
    C7512.
  - KO_HM/both show WARPGROUP 20.3 per stage instead of 16: a small extra sync. It is reported, and it slightly under-states their saving.

### M1: lift the 96-register consumer cap (fold the 2 producer warps), enabling GS=4 commit groups
- **Mechanism.** The 2 producer warps make the launch 576 threads (`FIXTURE…:5655`, `:8616 __launch_bounds__(NTL,1)`), and ptxas caps
  the kernel at 96 registers.
  - With a 512-thread launch bound (COMPILE-ONLY probe, `opus_scratch/kp3_lb_dev.cu`), ptxas allows 128.
  - GS=4 (4 k16 per wgmma commit group) then compiles with a properly pipelined wgmma: DEPBAR.LE 1 at 8 per stage instead of 16
    WARPGROUP ops, and no stage-loop spills. The 4 spill instructions are in the cold routing prologue (`FIXTURE` lines of
    `S.gen`/`S.ssp`).
  - Stage stream 306 → 296.9 instructions (−3%), and half as many wgmma wait points per stage (8 → 4).
- **Why it was blocked (MEASURED, 96 registers).**
  - GS=4 for every NTT: spills (108/220 B).
  - Per-NTT splits: NTT ≤ 1 spills; NTT ≤ 2 gives ptxas C7512 "wgmma serialized"; NTT ≤ 4 spills. The base fails the same way.
  - So KPERM3's freed scale registers do not unlock it; the cap does (`build/kp3_gs4*, kp3_gsn*, base_gsn2 .ptxas.log`).
  - A setmaxnreg rebalance (640-thread launch, producers dec 32, consumers inc 112; `kp3_rreg_dev.cu`) did NOT raise ptxas's allocation:
    still 96, and GS4 spilled in my placement. Result: UNRESOLVED, not closed.
- **Implementation path.** The producer duty is light: lane 0 issues one TMA per stage per ring and polls acquires. It could move into an
  elected lane of a consumer warp at slot-release time (refill-on-release, the pattern the non-WS skinny_ring builds already use).
  The risk is that the producer's blocking waits (ring full; doneAs in phase B) then stall that warp.
- **Numerics/portability.** Unchanged math (same products; accumulation order within a stage is unchanged). Pure kernel structure;
  portable to SGLang (same weights, one layout).
- **Value (CLAIMED).** At most the consumer-critical share × ~3–6%. Only worth building if P1 shows a non-trivial share.
- **Cheapest falsifier.** P1. If KO_both does not move moe_fused beyond A/A, M1 is worth ~0 (close it by MEASUREMENT then).
- **Deeper A-buffering (AFB=4, wait<2>/<3>)** compiled spill-free at 96 registers, but ptxas silently drained to DEPBAR.LE 0 everywhere
  (1024×), which is worse. Blocked at implementation level (MEASURED `build/afb4w*.ptxas.log`).
  - Re-test it at the 128 cap together with M1.
  - Note for any implementer: with W groups in flight the x-slot release must move from `ci == 0` (`FIXTURE…:8419`) to `ci == W-1`,
    or the x producer overwrites a slot still being read. My variant does this.

### M2: lossless compressed block scales, made cheap by the KPERM3 hoist (REVISIT, portability-blocked)
- **Mechanism.** Scales are 1024 of the 9216 B per warpgroup-stage (11.1%).
  - KPERM3 gives each lane exactly 8 scale bytes per stage (rows g, g+8 × blocks 4t+j) in one 8-byte load, built into only 4 scale pairs.
  - A 4-bit offset + per-group base, or a split 4 + 1-bit format with a per-matrix base, therefore costs only about 8–12 extra
    instructions per stage (CLAIMED) for −384 to −512 B per 9216 B (−4.2% to −5.6% of the WGS stream).
- **Evidence (MEASURED, judge generator only).** `opus_scratch/scale_stats.json`, `scale_span_all.json`:
  - Scale-byte entropy is 3.71 bits.
  - 98.5% of KPERM3 lane groups fit a 4-bit span.
  - The per-matrix byte span is 28–33. 5 of 64 matrices have span ≥ 32, so a fixed 5-bit per-matrix window needs an escape.
- **Portability.** This is lossless prepare-time compression with an exact per-layer fallback, and one layout per layer.
  - BUT it only pays if real Muse Spark NVFP4 checkpoints have a comparable scale spread.
  - Fitting the judge's log-normal generator would be "tuning to the test" (`AGENTS.md` portability HARD rule). No real-checkpoint data
    exists in this lane.
- **Cheapest falsifier (CPU, no GPU).** A scale-byte span/entropy census on one real NVFP4 MoE layer (w13 + w2) of the serving
  checkpoint. If per-lane-group spans exceed 4 bits in more than ~0.1% of groups, the format needs escapes and the direction is likely net
  negative. Not run here: no real weights, no downloads.
- **Value (CLAIMED).** If memory-bound, about −4% of WGS MoE time at T ≥ 32.

### M3: phase timeline (where the 27–45% bandwidth gap goes): diagnostic P2
- **What it is.** The kernel already has a per-CTA globaltimer timeline (`DBG(k)`):
  - 0 start, 1 routing done, 7 gather done, 6 ranges/join, 2 phase A end, 3 phase B end, 4 grid barrier, 5 end.
  - It is gated by `OKC_DEBUG` and a 4th scratch tensor. `_ma_make_scratch` (`FIXTURE…:13430`) passes only 3, so p.dbg is null.
- **What it gives.** One debug build gives fixed-cost versus streaming-phase time and the effective bandwidth of the phases themselves.
  That shows whether any consumer or layout work can matter at all, versus prologue, handoff and barrier.
- **Limit.** The 8 stamps per CTA perturb codegen slightly, so it is diagnostic only; clean timing stays on OKC_DEBUG=0 arms.

### M4 (CLOSED by impossibility argument within the stated instruction model): further dequant / scale-multiply cuts
- **Model.** E2M1 → bf16 by bit placement: field mask M = 0x81C081C0 per bf16x2; codes × 2^-126 keep exact zeros and subnormal 0.5. One
  instruction per LOP3/SHF/IMAD.
- **Single word.** No partition of the 32 code bits into 4 single-shift windows of M exists (`dq_partition.py`: 0 solutions). So at
  least one register needs two sources: ≥ 1 + 2 + 2 + 4 = 9 instructions. DQ7 achieves 9 (`FIXTURE…:5860-5870`).
  - Reason: M is invariant under rotation by 16, M = A ∪ (A+16). Translates cannot tile.
- **Two-word pairs.** With funnel shifts (SHF.W) over the 64-bit pair, no decode with ≤ 1 mixed register (16 instructions) exists
  (`dq64_partition.py`, `dq64_mix.py`: 0 solutions).
  - The search was validated: on a single word the same checker finds DQ7 among 108 nine-instruction decodes (`dq_validate.py`).
- **Scale multiply.** 4 HMUL2 per k16 is the 2-wide minimum. The scale is per (row, 16-K block), so it cannot move to B (x) or to the
  accumulator (that would need a fresh accumulator per k16).
- **What stays open.** Moving rotates to the FMA pipe (IMAD.HI/LO + LOP3) relieves the ALU pipe but adds issue slots. It helps only if the
  ALU pipe, not issue, binds; P1's KO_DQ versus KO_HM split answers that.
- Other encodings (PRMT LUTs) need ≥ 13 instructions per 8 weights plus per-scale table builds. My count is CLAIMED.

### M5 (low, untested): phase-A epilogue stores into xB as bf16x2
- **Mechanism.** Phase B could read xB MN-major (wgmma imm-trans-b = 1; the trans field is the last `0` in the `%8, 0/1, 1, 1, 0`
  operand list). Each thread's two tokens (2t, 2t+1) for one column would then be adjacent, so it stores 4 B instead of two 2 B stores
  (`FIXTURE…:8243`).
- **Value (CLAIMED tiny).** It sits on the A→B handoff path but is a small part of it. Exactness: the same products. The order of the
  MMA's internal accumulation is unverified.

### M6 (nothing to gain): KPERM3's own costs
The gather is 4 coalesced LDG.32 per chunk instead of 1 LDG.128, once per launch, ≤ a few rows per CTA. Phase B's permuted K is free.
Scale and code loads per lane per stage are already minimal: 4 × LDS.128 codes + 1 × LDS.64 scales.

## 4. Proposed H200 package (sealed by this report's md5; for root review; no GO is requested from Yannic by this lane)
**P1: consumer-criticality ladder** (timing only; arms NEVER candidates, never okc, never submitted)

- **Arms.** Generated by `opus_scratch/make_ko_fixture.py` (md5 in `MD5SUMS_opus_scratch`) from the pinned KPERM3 fixture
  `c2c6c567…`; manifest `opus_scratch/ko_fixtures/MANIFEST_KO.json`.

  | arm | file | md5 | stage instructions |
  |---|---|---|---|
  | A0 control | FIXTURE_KO_none | `746f9a61…` | 306 |
  | KO_dq | FIXTURE_KO_dq | `255092ff…` | 226 |
  | KO_hm | FIXTURE_KO_hm | `2a774bbb…` | 236 |
  | KO_both | FIXTURE_KO_both | `b22000e6…` | 155 |

  - Plus AA = a renamed copy of A0 (the J2 pybind-sharing rule).
  - Optional B0 = the base rnx3w (pre-KPERM3), giving KPERM3's own effect in the same run.
  - Every arm's MOE_CUDA_SRC device part md5 is `0a2c0925…`. That is the TU behind the compile receipts `build/ko_*.cubin`; the control's
    opcode stream equals KPERM3's.
  - The extension name is `_kp3ko_` plus per-arm defines, so no build dir is shared.
- **Prerequisites (root).**
  - A timing-only runner (no per-replay correctness gate, since KO outputs are wrong). It needs CUDA-graph replay of kernel_fn per scored
    shape, read-only cold-L2 sweep, A/A, balanced AB/BA order (≥ 8 blocks), warm-up after VM start, P4 clocks at a supported step, and a
    fresh results dir.
  - A separate interleaved per-kernel nsys pass on ALL arms (A0 KO1 A0' KO2 …) for moe_fused duration.
  - A per-side path gate: `st['kperm3']==1`, `moe_layout=='wgs_only'`, and the loaded extension's tag contains the arm's defines. A
    cuobjdump identity check of the loaded moe extension against `build/ko_*.cubin` (same opcode stream, ignoring line info).
  - The prepare sweep (`_np_moe_sweep`, `FIXTURE…:15076`) only checks launches, not numerics, so KO arms take the same path.
- **Shapes.** The 12 scored shapes. Primary read-out: the WGS-heavy d32/v16/v32 (and v1, d16 on the WGS-only base).
- **Pre-registered decision rule (fixed now).**
  - Let s = (T_A0 − T_KO_both) / T_A0 of moe_fused per shape (nsys and clean graph totals), with the A/A-corrected 95% CI.
  - If the CI of s lies within ±1% on every primary shape: the consumer instruction stream is off the critical path. CLOSE M1, GS4,
    AFB and dequant variants by MEASUREMENT, and expect KPERM3 itself ≈ EQUIVALENT.
  - If s ≥ 3% on a primary shape: consumer-critical. The bound on any further consumer saving is s × (instructions removed / 151). Build
    M1 first; KO_dq versus KO_hm tells whether the ALU pipe or issue binds.
  - In between: UNRESOLVED, report as such. No threshold changes after outcomes.
- **Cap (CLAIMED estimate, no hardware duration exists).** 5–6 arms × (prepare ≤ 270 s + clean timing ≈ 3 min + nsys ≈ 3 min), plus
  builds, ≈ 50 min. Hard cap 75 min warm box. One start attempt; under the standing weekend GO only if root's review passes.
- **P2 (optional, same session): timeline.** A0 with OKC_DEBUG=1 and a 4th scratch tensor of 132 × 8 u64. Needs a 3-line prepare edit,
  not generated by this lane, to stay inside my file ownership; root's builder owns it. Read p.dbg after one eager call and one graph
  replay per shape. Report per-CTA phase spans.

## 5. Tests done (all local, CPU or compile; no GPU kernel of the WGS MoE was run, per the no-sm_90a-WGS-on-sm_120 rule)
- sm_90a device-only compiles. Judge `~/.local/cuda13.0/nvcc13` (13.0.88, global compile slots) via `OKC_NOLOCK=1 dev/gpurun`, ≤ 1
  compile at a time, flags as `_ma_ext` (`compile.sh`).
  - 20 cubins: base, kp3, kp3_gs4, gsn1/2/4, base_gsn2, ko_none/dq/hm/both, afb2w1/4w2/4w3, bafb4w2/4w3, rreg_gs2/gs4, lb512_gs2/gs4.
  - `.sass` dumps were deleted (regenerate with `nvdisasm -c -gi build/X.cubin`); census JSONs kept.
- SASS census by source line (`census.py`), flush and epilogue excluded.
- CPU proofs: `dq_partition.py`, `dq64_partition.py`, `dq64_mix.py`, `dq_validate.py`.
- Judge-generator scale statistics (`scale_stats.py`, `scale_span_all.py`; `.venv` torch, CPU, `gpurun` cap 4 GB).
- TASK floor inversion (`sol_invert.py`) and bandwidth estimates (`bw_estimates.txt`).
- **Limits.**
  - No timing anywhere: static instruction counts are not time.
  - Throughput rates are CLAIMED from NVIDIA docs.
  - Distinct-expert counts are TASK-floor-derived means.
  - Board-file times include PDL waits.
  - The KO fixtures are generated and AST-parsed but never executed.
- **Housekeeping.** `dev/gpurun`'s stale-lock sweep printed harmless "Permission denied" for other users' /tmp locks; nothing was removed
  there. `opus_scratch/build/` holds 72 MB of regenerable cubins; keep them out of git.

## 6. Receipts
`opus_scratch/MD5SUMS_opus_scratch` (82 files) covers every script, JSON, log, cubin and KO fixture named above.
