# DESIGN r9 (judged): WV9, one warp-specialized FP8 GQA verify/decode kernel

2026-10-25 UTC, design stage only (no checks, no submits). This file judges `DESIGN_r9_roofline.md` (GV) and
`DESIGN_r9_prior-art.md` (WV9) and replaces both as the plan of record. Base: `cand_r8_frozen_a.py` (checks 4f2b5307
1.8586x and b0479874 1.8647x). Tags: [M] judge measurement (job id), [S] read in the FA3 source, [L] local, [D] derived
by arithmetic, [A] assumed and still to be tested. Arithmetic: `r9_design/score_r9_judge.py`.

## 0. Verdict

- The two studies land on the **same kernel**:
  - 1 CTA/SM, 384 threads. A producer warpgroup gathers 128-B K/V rows through a page-table ring into an mbarrier
    cp.async ring and byte-transposes V.
  - Two consumer warpgroups, one per KV head, each with M = 64 rows (8 tokens x 8 heads). QK is FP8 wgmma SS and PV is
    FP8 wgmma RS.
  - The split is token-uniform. B >= 2 merges in a PDL kernel; sliding B1 merges over DSMEM in a cluster.
  - They differ in build order, in a few predictions, and in details (S double buffer, Vt ring, a separate probe
    check).
- **Chosen: WV9 as specified here.** The skeleton and incremental build come from prior-art (judge-proven pieces
  first). The per-tile budget, the L=1 reuse for decode and the cluster-16 sliding v1 come from roofline. The
  consumer-loop modes are merged into one lab, so overlap is not a separate check.
- **Fact-check result (section 1):**
  - Kept: every measured number both designs cite matched the logs.
  - Struck: roofline's sliding v1 6.0 us (it contradicts the measured SL chain), and with it roofline's 2.47x mid.
  - Struck: prior-art's "FA3/WV8 at ~55% XU duty" (R8 measured ~42%).
  - Demoted: XQA's last-arriver merge (other tracks measured it slower).
  - Corrected: the S0 premise. The 2.8 TB/s from WV8 LOADONLY confounds a 2-wave grid with consumer-issued loads.
- **Predicted (mid / pessimistic / optimistic):** 1.859 -> **2.30 / 2.12 / 2.46** after stage 3. Stage 1 alone (full
  v16/v32 + sliding v16/v32 + full v1) gives **2.16 / 2.05 / 2.25**. The board was 2.844 leader, #50 2.090, #100 1.875.
- **Checks:** L1, F1, L2, F2 are the core (4 checks); L3/F3 are optional (2); 2 are reserved. Each lab is an
  import-time paired A/B against the board route in the same run, and each frozen file falls back to the board route
  per shape.

## 1. Fact check of both designs against the measurements

| claim (source) | measured evidence | verdict |
|---|---|---|
| judge time = raw - 4.1..4.3 us; +1.15 us per extra graph node (roofline) | 4f2b5307 JSON `replay_overhead`: one 5248, two 6400 -> two - one = 1152 ns, overhead 4096-4320 ns [M] | keep |
| C1 full d16/d32 at 3.47/3.53 TB/s, 19.0 cycles/key (both) | 327.68 MB / 94.33 us, 655.36 MB / 185.87 us; 186.0 us x 1.98 GHz / 19.4K keys per SM = 19.0 [M 4f2b5307] | keep |
| FA3 h128 2.12/2.27 TB/s, 29.5-31.6 cycles/key (both) | main 154.8 / 288.7 us [M 4f2b5307] | keep |
| FA3 paged non-TMA: page table loaded per tile, then K/V issue; kStages = 2 on sm_90 (prior-art) | `load_page_table(n_block)` precedes `load_K` in every producer iteration (mainloop L1028-1045); `kStages = Arch >= 90 ? 2 : ...` (launch template L48); with FP8 the producer also runs `copy_Vt_to_V`, which waits on the previous V landing [S] | keep (cause of 2.3 us/tile = 2 dependent DRAM trips is [A]; ncu N1 confirms) |
| WV8 ~60 warp-instr/key; 613-cycle issue phase; softmax 1162-1183; byte transpose 907 vs f16 conversion 838 (both) | R8-1/R8-2 PROF: 477 dyn instr/warp/64-key tile x 8 warps / 64 keys = 59.6 [M 08cc367c, 7f83279f] | keep |
| "the WV ring alone moves only 2.8 TB/s, so the consumers' loads are the cause" (roofline, the S0 premise) | LOADONLY 122.3 / 233.8 us incl. 4.74 graph = 2.79 / 2.86 TB/s [M 08cc367c]; but it ran at s33/s16 = 528/512 CTAs on 264 slots (2 waves, +-7.5% agentic tail) with a CTA barrier per tile | **correct:** the 2.8 is a lower bound with confounds; R1 (producer bandwidth) stays open |
| FA3/WV8 at about 55% XU duty (prior-art 0.6) | R8 analysis: WV8 2376 cycles per CTA-tile vs XU ~1056; FA3 1861 per 64 keys vs XU ~768: **~42%** [D from M] | **strike 55%**, use ~42% |
| XU pack: e4m3x2 F2FP shares MUFU at 16/clk (prior-art) vs runs beside it (roofline) | sm_120 probe: ex2 34.0 vs ex2+pack 34.6 units (pack at ~32 instr-lanes/clk, off MUFU) [L]; sm_90 unknown | open (R2). **Not structural:** even shared, XU per 128-key tile is 1,568 cycles of 2,445 memory (64%) |
| consumer loop 417 SASS/warp/128-key tile = 26 warp-instr/key, 140 regs, 0 spills, no C7514 (prior-art probe) | `r9_prior_art/wv9_probe_sm90a.cu` header [L] (consumer only; producer/transposer add ~6-9/key) | keep. Roofline's "2,640 consumer instr/tile" estimate is low; use the probe's 3,336 |
| 7 clusters of 16 co-reside at 1 CTA/SM (roofline) | `[sl-occ] sl/n16/pad120k:120k:7` [M R3/R4 logs] | keep; so full B1 at cluster 16 covers 112 SMs, not 132 |
| **sliding v1 -> 6.0 us [5-7.5] (roofline)** | SL d1 (L=1, same seq -> PT -> KV chain, cluster 16): kvland 1.79-2.05, tiles 2.82-3.33, cbar 3.84, merge 4.35, store 5.38 -> judge 7.17 [M b3dde664, 4f2b5307]; SL v1 L8: cbar1 -> merge 1.5-1.8 us, merge -> store 1.0 us; WV s33/d/f kernel alone 6.1 us warm for one tile [M] | **strike.** Verify needs the d1 chain plus 8x the merge rows: chain 2.0-2.3 + 3 tiles ~1.0 + partial/cbar 0.5 + DSMEM merge 1.0-1.5 + epilogue 1.0 = 5.5-6.3 us span + ~1.8 node -> **7.75 mid [6.8-9]** (prior-art's 8 is consistent) |
| sliding d1 7.17 -> 6.2 by removing the tile-phase conversions (roofline S5) | tile phase 1.0-1.3 us [M b3dde664] | plausible, small (+1.0% for d1/d16/d32 together); last stage |
| full v16/v32 108/208 (roofline), 110/210 (prior-art) | needs ~88-90% of C1's bandwidth from one producer warp per SM; nothing measured yet | keep as mid with a range, but **112/215** to carry a merge + new-token tile of ~1.5-2 us and a static-split tail in L1 |
| sliding v16 9.0, v32 11.5-12 (both) | SL v16 LAB: kvland 3.3-4.4, **tiles 10.2-11.8** (7 us of mma.sync conversion), merge 14.1-15.1, exit 15.9 [M b3dde664] | keep for the fused version (L2: 9.5/12.5); L1 runs behind the board pre-kernel: **10.5/13.5** |
| full v1 12.5-13, full d1 12-12.5 (both) | wv8 s132: 9.5 x 64-key tiles x 2,146 cycles = 10.3 us of serial chain [M 85d88615]; SL-full d1: kvissue throttled 3.6-6.4 us, first landing 5.6-7.4 [M a653b762] | keep the direction; use **13.5 / 13.5 mid** (cold 20.5 MB at B1 ramps to ~2.6-3 TB/s) |
| XQA last-arriver merge (atom.inc) as an A/B (prior-art M7) | MoE c59ef1f5: last-arriver combine "far slower" (the last CTA serializes); bf16 b157635c: self-resetting atomic workspace slower than fill + atomics [M] | **demote:** PDL merge only |
| cluster merge for full d1 with 16 x 8 clusters tiling 132 SMs (roofline) | 7 clusters of 16 fit [M] | **drop:** cluster 2/4 pre-merge only as an A/B |

## 2. The design: WV9

### 2.1 Kernel and roles
`wv9_kernel<BN in {64,128}, L in {1,8}, ST, MODE, VAR>`, `__launch_bounds__(384, 1)`, one CTA per SM, separate
load_inline extension `ad_wv9_*` (the board's builds are untouched).

| warps | role | per BN=128 tile (both heads) |
|---|---|---|
| WG0 w0 (+w3 as the LOADERS=2 knob) | **loader** (`setmaxnreg.dec` 40, 56 if Q prologue needs it). Page-table ring 2-4 tiles ahead: one LDG.128 per lane covers 128 entries, STS'd to a 512 B slot, LDS broadcast per row (a register mapping spilled in the probe). `cp.async.cg` 16 B with the COAL mapping (4 whole 128-B rows per LDGSTS, judge-proven in wv8 8192). Zero-fill rows past the segment end (E4M3 0x7F is NaN, and 0 x NaN poisons PV). `cp.async.mbarrier.arrive.noinc landed[s]` | 64 LDGSTS + ~150 address/PT/barrier instr |
| WG0 w1-w2 | **transposer**: wait `landed[s]`; Vraw[s] -> Vt[s] (2 heads x 64 dims x BN keys, K-major, SW128, keys permuted to the P fragment order). Starts with the **wv8 512 byte transpose (judge-proven)**; FA3's LDSM.T + PRMT + STSM is a VAR bit. From L2 it also patches the new-token rows (STS of the stored FP8 bytes). Then `fence.proxy.async` and a per-thread arrive on `full[s]` | ~512 warp-instr on 2 warps, off the consumers' path |
| WG0 w3 | L1: second loader (knob) or idle. From L2: schedule (segment list from fresh `cache_seqlens`), then Q prologue (RMSNorm, RoPE on sliding, E4M3) into `Q[slot]`, `fence.proxy.async`, then `q_full` | - |
| WG1, WG2 | **consumers**, KV head h (`setmaxnreg.inc` 232). QK: 2 x QGMMA m64nBNk32 e4m3 SS (Q + 64h, K + 64h). Softmax in FP32, P -> E4M3 with FA3's 2^8 offset. PV: BN/32 x QGMMA m64n64k32 RS (P in registers, Vt from smem). `fence.proxy.async` after each `full[s]` wait (cheap: consumers have no cp.async in flight). After PV(k) completes: per-thread arrive on `empty[s]` (count 256 + 64 transposer) | probe: 417 SASS/warp |

Consumer MODE (template, all three in the L1 lab; the default is chosen by the judge):
- `SYNC`: QK -> wait -> softmax -> PV -> wait.
- `OVL`: FA3 IntraWGOverlap. QK(k) and PV(k-1) are in flight together, `wait<1>`, softmax(k), `wait<0>`; single S. The
  probe shows 140 registers.
- `OVL2S`: QK(k+1) is issued before softmax(k), with a second S (64 registers; predicted ~204 of 232, [A]).

### 2.2 Shared memory
- Per stage: K[s] 16 KB + Vraw[s] 16 KB + Vt[s] 16 KB (BN=128). There is one barrier triple (landed/full/empty) per
  stage. That is the simplest protocol to make racecheck-clean (lesson 3); roofline's decoupled Vt ring is a later knob
  only if PROF shows ring starvation.
- BN=128: 4 stages = 192 KB + Q 2 slots x 8 KB + PT slots + barriers ~ **211 KB** (fits in 227 KB; 1 CTA/SM).
  BN=64: 6 stages x 24 KB + Q = ~162 KB.
- In flight per SM: 2-3 stages x 32 KB = 64-96 KB. The lab measured that 32 KB/SM in flight already streams at
  4.2+ TB/s [M ab35bbb3].

### 2.3 Split, merge, prologue (by stage)
| | L1 (first lab) | L2 (fusion) |
|---|---|---|
| prologue | the board's hybrid pre-kernel (q8 + new K/V into the cache). WV9 is stream-ordered after it, without PDL, so lesson 2 does not arise | FUSE in WG0 (w3 Q, transposer new tokens); no pre-kernel; WV9 is the first node |
| split | static per request, grid = B x splits <= 132 (B16 x 8, B32 x 4, sliding B16 x 8 / B32 x 4, B1 s132) | token-uniform in-kernel (FlashMLA metadata: prefix over fresh lengths, CTA c takes units [cU/G, (c+1)U/G)); deterministic, no atomics, no cross-call state |
| merge | partials in **wv8's ws/wsl layout, so the judge-proven `wv8_merge` (PDL, SASS-checked) is reused unchanged** | `wv9_merge` v2 (variable segments per row, PDL, `ld.global.cg` asm volatile after `griddepcontrol.wait`, SASS check: no ws load before ACQBULK); sliding v1: cluster 16 (A/B 8) with SL v2's one-round DSMEM merge and in-kernel epilogue |

Masks are applied by tile type, so interior tiles are mask-free:
- the window start (per row: seq + j - 2047);
- the ragged last cache tile;
- the causal new-token tile;
- L=1 invalid rows (only warp 0's rows 0-7 run the softmax; the wasted tensor work is not the binding pipe).

### 2.4 Routes after the plan
| shape | route | L / BN | split / merge |
|---|---|---|---|
| full v16 / v32 | WV9 | 8 / 128 | static (L1) -> token-uniform (L2); PDL |
| sliding v16 / v32 | WV9 | 8 / 64 | static -> token-uniform; PDL |
| full v1 | WV9 | 8 / 64 | s132; PDL (cluster 2/4 pre-merge as an A/B in L2) |
| full d1 | WV9 L=1 (L2) | 1 / 128 | s132; PDL |
| sliding v1 | WV9 cluster (L2) | 8 / 64 | 1 cluster of 16 (A/B 8); DSMEM |
| sliding d1/d16/d32 | SL (board); WV9 L=1 A/B in L3 | 1 / 64 | cluster / PDL |
| full d16 / d32 | C1 (board), unchanged | - | 98% of the practical floor |

Everything else (dp heads, q_len > 8, non-power-of-2 pages, failed build, failed import self-check) routes to the
board's route for that shape (lesson 6). Span guards follow the board's 0.8-1.25x rule.

### 2.5 Per-tile budget (BN=128, one SM, 16,384 scores; memory 32 KB at C1's 3.5 TB/s = 2,445 cycles)
| pipe | cycles | share |
|---|---|---|
| XU: 66 MUFU/warp (+32 F2FP if shared with MUFU), 2 consumer warps per SMSP, 8 cycles per warp-instr | 1,056-1,568 | 43-64% [L/A] |
| issue: consumers 3,336 + transposer 512 + loader ~220 warp-instr / 4 per clk | ~1,020 | 42% [L/D] |
| tensor: 4.2 MFLOP FP8 at 8,192/clk (70% efficiency) | 512-730 | 21-30% [D] |
| smem traffic: ~104 KB / 128 B per clk | ~810 | 33% [D] |

Every pipe fits under memory if the phases overlap. Even `SYNC`, with the loads decoupled, sums to about 1,800-2,400
cycles per tile per WG, close to memory. So the producer is the core fix, and overlap is the margin [D].

## 3. Predicted times and score (synthesized; `r9_design/score_r9_judge.py`)

| shape | board | mid | pess | opt | stage |
|---|---|---|---|---|---|
| full v16 | 160.88 | 112 -> 110 | 125 | 100 | L1 -> L2 |
| full v32 | 296.44 | 215 -> 211 | 245 | 192 | L1 -> L2 |
| sliding v16 | 17.21 | 10.5 -> 9.5 | 12.5 | 8.0 | L1 -> L2 |
| sliding v32 | 25.85 | 13.5 -> 12.5 | 16.0 | 10.5 | L1 -> L2 |
| full v1 | 20.99 | 14.5 -> 13.5 | 17.0 | 12.0 | L1 -> L2 |
| full d1 | 17.99 | 13.5 | 16.5 | 12.0 | L2 |
| sliding v1 | 10.02 | 7.75 | 9.0 | 6.8 | L2 |
| sliding d1/d16/d32 | 7.17/9.36/13.49 | 6.7/8.8/12.6 | board | 6.2/8.3/12.0 | L3 |

| after | mid | pess | opt |
|---|---|---|---|
| L1+F1: full v16/v32 | 2.024 (+8.9%) | 1.966 | 2.069 |
| + sliding v16/v32 (same lab) | 2.113 | 2.024 | 2.188 |
| + full v1 (same lab) | **2.163 (+16.4%)** | 2.052 | 2.253 |
| L2+F2: + full d1, sliding v1, fusion | **2.304 (+23.9%)** | 2.116 | 2.457 |
| L3+F3: + sliding decode | 2.329 | 2.116 | 2.512 |

The mid is about rank 25-30 on today's board, and the optimistic case about rank 5. The leader (2.844) needs every
optimistic number plus sliding decode near 5/7/10 us.

## 4. Staged build order (highest expected gain per check first)

Every lab file is `cand_r8_frozen_a.py` (or the latest frozen) byte-identical, plus an appended, import-time,
sm_90-only lab that builds `ad_wv9_*` as a separate extension. The protocol is R8's:
- synthetic scored-shape inputs (ctx 80000, agentic +-7.5%, page 1), 2 seeds;
- a 512 MB cold-L2 flush before every replay, CUDA-graph replay;
- screen on the median of 15; finalists by 3 x 25 alternating replays paired with the board route in the same run;
- every config self-checked against FP32 torch with the same E4M3 q (reject at err > 0.03; new K/V bit-exact).

Hypothesis in NOTES.md before launch; one of our checks in flight at a time. Keep wv9 instantiations at 16 or fewer:
the board already builds about 157 s of extensions, and a run has 15 minutes including compiles.

Local gates for every stage, before any check:
- `WV9_EMU` build: QGMMA -> mma.sync m16n8k32 e4m3 over the same swizzled smem (as wv8's emu_qk/emu_pv8); the same
  roles, mbarriers and cp.async arrives; setmaxnreg compiled out.
- `r9/test_wv9.py`: 16 tests + 12 scored + nearby (B 1-40, ctx 1..120K and 1M, L 1-8, pages 1/16/64, kv 1/64, window
  edges, agentic/mixed), eager + graph replays on fresh inputs.
- compute-sanitizer racecheck/synccheck/memcheck = 0.
- sm_90a: `ptxas -v` with 0 spills, no C7514; SASS has the QGMMA counts, USETMAXREG, ARRIVES.LDGSTSBAR.
- Judge-like replays >= 121 on every changed route. Clusters are tested locally with portable sizes <= 8 (the 5070 Ti
  has no cluster 16).

| stage | scope | judge A/B in the same run | pre-registered rule | expected (mid / pess) | checks | gain per check |
|---|---|---|---|---|---|---|
| **L1** (lab) | WV9 core behind the board pre-kernel, static splits, wv8_merge | full v16/v32 (BN128) and, if the build fits, sliding v16/v32 + full v1 (BN64). Grid: MODE {SYNC, OVL, OVL2S} x loaders {1, 2} x stages {3, 4} (BN64: {4, 6}) x splits {~132/B, 2x}. Diagnostics (wrong by design): LOADONLY with loaders {1, 2, 4} against C1 decode on the same pool (R1); NOEXP, NOPV. PROF clock64 phase sums per role. XU microbench (ex2 / e4m3x2 / f16x2 / 2:1 mix at 8 consumer warps per SM; R2) unless the rental answered it. Occupancy line for 211/162 KB at cluster 2/4/8/16. Side-car if build time allows: the R4-2 SL source for sliding d1 / full d1 vs the board SL (NOTES R4-6: ~+1.5% if the regression is the source) | per shape: >= 5% under h128 (full v16/v32) or >= 3% under the board route (others) in FINAL on both seeds -> freeze. R1 decides: LOADONLY >= 3.3 TB/s at 1 CTA/SM -> keep 1 CTA/SM; else loaders 4 / split K-V loaders, BN64 | +16.4% / +10.4% | 1 | (with F1) ~8%/check |
| **F1** (frozen) | `cand_r9_frozen_a.py` = base + wv9 build (winning variants only, no tuning code) + table entries | the 12 scored shapes | passes, content_hash MATCH, per-shape times at the lab's prediction | banks L1 | 1 | |
| **L2** (lab) | fusion and B1 | FUSE (no pre-kernel) vs pre; token-uniform vs static + merge v2; sliding v1 cluster {8, 16} vs board WV s33/d/f; full d1 L=1 vs SL-full n2/c132; full v1 pre-merge {none, cluster 2, 4}; consumer bits only if L1 PROF shows XU-bound: poly-exp {12.5, 25%}, ones-column row sum, LAZY. globaltimer phase stamps on B1/sliding (as SL LAB) | same rule (>= 3%) | +6.5% / +3.1% on top | 1 | (with F2) ~3%/check |
| **F2** (frozen) | cumulative frozen file | scored shapes | as F1 | | 1 | |
| L3 (lab, optional) | sliding decode on WV9 L=1 vs SL n16 / n6/p / n7/p; robustness: 8 seeds + nearby B 8/24/40, ctx 40K/120K, page 16/64, kv 1/64 paired against the board | same rule; nearby must not be drastically slower | +1.1% / 0 | 1 | ~0.5%/check |
| F3 (optional) | final frozen | | | | 1 | |
| reserve | review fixes | | | | 2 | |

Order rationale:
- L1 carries the largest gain (+8.9% from full v16/v32 alone). It builds the core every later stage reuses.
- L1 adds sliding v16/v32 and full v1 for only a few instantiations, because window masks and the pre-kernel path
  already exist (WV /f and hyb).
- If L1 misses the 5% gate at full v16/v32, the sliding verify shapes can still win: SL spends 7 us in conversion-bound
  mma.sync tiles there. The lab measures them either way.
- L2 holds the new mechanisms (FUSE, scheduler, cluster): more risk for less gain.
- L3 is worth about 1%.
- Effort: the core plus emulation plus tests is about 1-1.5 agent-days, so L1 lands at the earliest late on 10-25 or on
  10-26. L2 needs about 1 more day.

## 5. H200 rental (ncu): what to run and what each decides

Setup per RUNBOOK: lock clocks with `nvidia-smi -lgc 1980,1980` and pass `--clock-control none`; pause DCGM; grep the
output for ERR_NVGPUCTRPERM. Order by value per minute. N1-N4 run on existing files.

| # | item (h200 entry) | metrics | decides |
|---|---|---|---|
| N1 | FA3 h128 main at full v32 (`attention.nx.ncu.board_multi`) | `--set full` + source-level PC sampling: stall reasons per SASS line (producer `long_scoreboard` at the page-table LDG and at the `copy_Vt_to_V` landing wait; consumers waiting on pipeline barriers); `dram__throughput.avg.pct_of_peak_sustained_elapsed`; `sm__inst_executed_pipe_xu`; tensor pipe active | M2 diagnosis: producer-bound -> the PT ring + deeper stages is the fix (WV9 default loaders 1, PT 2 ahead). If consumers are `math_pipe_throttle` on XU, R2 binds -> poly-exp moves into L1 |
| N2 | XU microbench (new, ~50 lines, add to `experiments/attention_decode.py`) | ex2 / `cvt.rn.satfinite.e4m3x2.f32` / f16x2 / 2:1 mix, 8 and 32 warps/SM; `--metrics regex:sm__inst_executed_pipe_.*,regex:sm__pipe_.*_cycles_active` (run `ncu --query-metrics` for the exact names first) | R2: the pipe the F2FP lands on and whether mix time = sum or max -> XU 1.0 or 1.5 lane-ops per score; drops the microbench from L1 |
| N3 | WV8 25089 at full v16 s33 (`attention.nx.ncu.wv_force_v16`, pointed at the r8 wv8 build) | PC-sampled stalls per phase: `lg_throttle`/`mio_throttle` in the 613-cycle issue phase, `math_pipe_throttle` in softmax, `barrier` | confirms that consumer-issued loads and the CTA barrier cost the time, which the producer warp removes |
| N4 | C1 dec_kernel at full d32 (in board_multi) | `dram__bytes_read.sum.per_second`, `smsp__warp_issue_stalled_lg_throttle`, LDGSTS requests | the bytes-in-flight yardstick for the loader design |
| N5 | nsys of board sliding v1 (WV s33/d/f + wv_merge) | kernel spans, PDL overlap of the merge | where 6.1 + 2.5 us go; how much a cluster merge can save (L2 sliding v1) |
| N6 | WV9-LOADONLY skeleton, only if built before the rental | GB/s vs loaders {1, 2, 4} x stages {3, 4, 5} x PT-ahead {1, 2, 4}; `lg_throttle` on the loader warp; `dram__throughput` | R1 at zero check cost; sets the L1 defaults |
| N7 | WV9 core (a later rental, after L1) | `--set full -k regex:wv9_kernel`: stalls per role (consumer `barrier`/mbarrier wait = starvation vs `math_pipe_throttle`), XU/tensor pipe %, DRAM % side by side with h128 and C1 | R3: whether the overlap is real (time near max(pipes), not their sum) |

`attention.nx.lab.wv_fence` in `order_next.txt` was answered by check 4bb66d03 (fence hypothesis refuted). It should
yield its slot to N1-N3.

## 6. Risks
| # | risk | evidence | test | fallback |
|---|---|---|---|---|
| R1 | 1-2 loader warps at 1 CTA/SM can't sustain >= 3.3 TB/s on page-1 128-B gathers | for: C1 3.5 TB/s with 8 issuing warps/SM; 32 KB/SM in flight streams at 4.2 TB/s [M]. against: WV8 LOADONLY 2.8 (confounded, section 1); FA3's producer WG 2.2 (PT-synchronous, 2 stages) | N6 on the rental, else the L1 LOADONLY sweep | 4 loader warps (WG0 loads, consumers transpose as wv8 did), split K/V loaders, BN64 x 6 stages |
| R2 | F2FP shares MUFU -> XU 64% of memory instead of 43% | sm_120 runs them side by side [L]; sm_90 unknown | N2, else the L1 microbench | poly-exp 12.5-25% (only if XU-bound: in issue-bound WV8 it lost 3-6% [M]) |
| R3 | OVL/OVL2S don't overlap (hidden `wait_group 0`, register spill at 2S) | probe 140 regs with single S [L] | free: sm_90a ptxas/SASS (WARPGROUP.DEPBAR placement); L1 MODE A/B + PROF; N7 | SYNC with the producer (section 2.5: close to memory-bound anyway) |
| R4 | new-token / window / ragged masks or barrier phases wrong on H200 only | the SL race of round 3 was found by review, not by tests | emulation + racecheck; judge-like replays >= 121; the lab self-check on every config | board route per shape |
| R5 | build time pushes the run past 15 minutes | board ~157 s of builds | local cold-compile timing of the lab file; <= 16 wv9 instantiations | trim variants; the frozen files carry only the winners |

## 7. Rejected, and why
- **A separate S0 probe check (roofline):** it costs a queue slot and freezes nothing. Its three probes are variants of
  the L1 build or run free on the rental (N2, N6).
- **Roofline's sliding v1 6.0 us and 2.47x mid:** they contradict the measured SL chain (section 1).
- **OVL2S as the default, and a decoupled Vt ring:** registers (R3) and barrier complexity (lesson 3). Both stay
  variants.
- **Prior-art's separate "overlap" lab (S2):** MODE is a template bit, so one lab A/Bs SYNC/OVL/OVL2S.
- **Prior-art's WV9-D (mma.sync consumer for full d1):** L=1 on the same wgmma consumer avoids a second consumer type.
  WV9-D is the fallback if the L=1 waste shows in PROF.
- **XQA last-arriver merge:** measured slower on two other tracks (MoE c59ef1f5, bf16 b157635c).
- **Cluster-16 merge for full d1:** only 7 clusters of 16 co-reside (112 SMs).
- **More FA3 h128 tuning:** the split count is flat to +-1% over 16 seeds [M b0479874]. Patching FA3 is impossible
  (binary in the image).
- **More WV8 variant bits:** closed by R8. INTV +3-4%, poly-exp +3-6%, LAZY ~0, +1 stage ~0, XWG no per-tile gain [M].
- **mma.sync verify (C1 vf, SL verify tiles):** sm_90 has no native e4m3 mma.sync; vf measured 306/581 us at v16/v32
  [M b1c44eac].
- **Per-row TMA / cp.async.bulk per row:** 2.1x slower, issue-bound [M 4bb66d03].
- **XQA geometry (one CTA per KV head, 64-B gathers):** 2.29 vs 3.69 TB/s [M cbdc008d].
- **Token-parallel decode kernel for verify (decv):** L x the KV reads; full v16 615 vs h128 164 us [M 6a246b9c].
- **f16 S / ex2.f16x2:** 2 MUFU per f16x2 on sm_90a [L], and less precise than FA3's FP32 S.
- **Not considered (integrity):**
  - reading only the page-table tail on B1 (works only because the generator sizes the pool to seq + L);
  - L2 persistence or prefetch to beat the flush;
  - anything that skips keys or caches across calls;
  - Q coarser than E4M3.
  P stays E4M3 with FA3's 2^8 offset, as in SGLang's FA3 FP8 path and the board's wv8 25089 (checked).

## 8. Upstream value
A Hopper GQA-packed FP8 paged decode + speculative-verify kernel:
- both KV heads of a tp8 shard share each 128-B row gather;
- M = 64 per KV head (XQA's spec-dec geometry);
- a page-table ring that removes FA3's per-tile page-table trip;
- an in-kernel token-uniform split;
- one main kernel + one PDL merge instead of SGLang's 9 launches per sliding call.

It is page-size generic (1/16/64) and kv_scale generic.

## 9. Pointers
- Inputs:
  - `DESIGN_r9_roofline.md` and `DESIGN_r9_prior-art.md` (superseded by this file);
  - `profiles/cand_r8_frozen_a.4f2b53078a224cf9.{txt,json}`;
  - `profiles/cand_r4_lab.b3dde664e8a7471f.log` and `cand_r4c_lab.5e8f950e9e854692.log` (SL LAB phases);
  - `r8/profiles/cand_r8_lab{1..4}.*.log`, `cand_r8_rob.b04798743e354161.log`;
  - `dev/h200_lab/RESULTS.md`, `h200/notes/attention_decode_lab_r7.md`, `h200/candidates/attention_decode/round8/NOTE.md`.
- Code to reuse:
  - `r8/wv8.cu`: SS QK descriptors, the 512 FP8PV byte transpose, 8192 COAL, wv8_merge, WV_EMU;
  - `r4/sl.cu`: the v2 DSMEM merge and the RoPE prologue;
  - `r9_prior_art/wv9_probe_sm90a.cu`: the role skeleton, mbarrier/arrive asm, the IntraWGOverlap order;
  - `dev/r8ad/mk_r8lab.py` and `mk_r8freeze.py`: the lab and freeze generators.
- Arithmetic: `r9_design/score_r9_judge.py`.
