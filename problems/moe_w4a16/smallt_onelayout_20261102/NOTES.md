# smallt_onelayout_20261102: a T <= 16 MoE path on the single WGS/KPERM3 layout

Owner: implementation sub-agent (Claude Opus 5.5) for T3, team NotPellew. Started 2026-11-02 11:09 UTC.
Base: `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py` md5 `4e48974e59cfeb27bda5ba43813d6986` (Sol's portable
derivative of keell0renz's Apache-2.0 MoE: one WGS bank, KPERM3 + SC6, BF16 boundaries, fences, cooperative launch).

Labels: MEASURED = from a named receipt; CLAIMED = estimate, with its basis. No H200, judge or timing run was made here.

## The gap this lane attacks (CLAIMED from trxphxle's MEASURED MoE-board runs; source `../../decode_layer/pubbase_20261102/trx/AUDIT_opus.md` P1 row)

| T | WGS on one layout | multi-layout tiny/mid | gap |
|---|---|---|---|
| 1 | 39.8 us | 25.3 us | 14.5 us |
| 8 | 77.0 us | 63.8 us | 13.2 us |
| 16 | 106.4 us | 95.6 us | 10.8 us |

The gap is about the same size at every T, so most of it is fixed cost, not per-byte efficiency. The same WGS
kernel equals the multi-layout files at T = 128/256, so its stage loop is not the problem. Where the fixed cost sits,
from reading the base and from the H200 T0 0871 receipts (`dev/research/problem_owners_2026-10-31/moe/t0_actual0871_results_v1/REPORT.md`,
MEASURED on an instrumented one-bank WGS build, 5 replays, medians):

- startup: route end -> first weight stage ready = 7.5 us at bs1; of that, join -> first weight TMA request 1.9 us and
  first request -> stage 0 ready 4.8 us. The first weight request waits for routing, the cost-weighted range search,
  the global x gather and the CTA-wide join. The tiny builds issue their first two units before routing (FAST1).
- stream-K split units: at T = 1 a CTA owns ~10 stages and a unit is 16, so almost every unit is cut between 2-3
  CTAs: partial red.adds, counts and a read-back finisher, exposed at the end of each phase.
- phase B x: the x producer polls `doneAs` per stage (an L2 round trip each) before each xB TMA.
- final pass: one CTA per token at M <= 16, two passes over 8 FP32 rows of 16 KB (one SM, about 2 us CLAIMED).

None of these is a constant in the base, so knob-only arms can only touch the edges.

## Phase A: knob-only arm (done 2026-11-02 11:36 UTC)

| arm | file (md5) | what changed | why it might win | compile (nvcc 13.0, sm_90a, MEASURED) |
|---|---|---|---|---|
| PA1 | `cand_pa1_nopace16.py` (`ee6c165705388d59cfc1687a3c303a1a`) | the weight producer's pacing (stage n issued only after stage n-2 landed) is off at M <= 16; unchanged at 17..64 | the pacing was tuned (keell E371/E372) only where WGS ran upstream, M 17..64. At M <= 16 each CTA has only ~10 phase-A stages and the first stage takes 4.8 us to land (0871), so the pacing holds the third stage back for the whole cold start | PASS vs base. PRMT build: regs 96, spill 0/0, instr 24249 -> 24253, WAR flags 2 = base. Natural SC6W+PRMT build (`compile_exact_pa1.py`): regs 96, spill 0/0, instr 24587 -> 24591, WAR 2. Logs: `cand_pa1_nopace16.preflight.{log,json}`, `compile_exact_pa1.preflight.log` |

Expected effect: CLAIMED 0 to +1 us at T = 1/8 and about 0 at T = 16, sign uncertain (pacing measured as a win at M
17..64 upstream). Below the 2 % MoE noise band on the board; only a paired comparison with the unchanged base can
show it. Not tested: any change to WGS_NS / x-ring sizes (M-RINGNS: deeper rings lost in the tiny builds; KB).
B4FIN (the brief's first example) does not exist in this base: keell's source has the `OKC_B4L` define with no code
behind it. It exists only in trx's decode MoE source (`cand_trx_p.py`, `OKC_B4FIN`, used at 16 < M <= 32); there,
extending it to M <= 16 is a one-line dispatch change, but it is a decode_layer file, not a MoE-board arm.

Gate status: compile-only. Not reviewed, no H200 soak (the change touches the weight producer's mbarrier waits, so the
2,000-replay soak applies before any submit).

## Phase B: SOW v1, ready for one judge check (2026-11-02 12:14 UTC)

PA1 note: once SOW runs at M <= 8, PA1 (WGS pacing at M <= 16) can only affect M = 9..16; it is not folded in.

### Candidates (all derived by `make_phaseB.py` from the base, additions only; md5 in `MD5SUMS`)

| file | md5 | what |
|---|---|---|
| `cand_sow8_v1.py` | `02e52881bb595e0d2dee904410b5e930` | **the check candidate**: base + SOW at M <= 8 (bs1, bs8 and nearby); WGS main unchanged at M >= 9 |
| `cand_sow16_v1.py` | `8c8336b13b14c46692d31230e631eca3` | same kernel, SOW at M <= 16 (only if a bs16 measurement is wanted; the base is at parity with c1b there) |
| `local/cand_sow8_v1_sm120.py` | `be7c51d445b97177381c46ea64cbf8b0` | TEST FIXTURE, never submit: no WGS build, 2-slot ring (sm_120 has 99 KB smem per block) |

Kernel source `sow_src.py` (md5 `b765cc76…`), embedded verbatim. Module: one more `load_inline` per layer and scale
regime through the base's `_ext` / `ALT_SRCS` hook (`("@sow", "-DOKS_NS=3") + state["sfxm"]`). State adds
`sow_ext` and `sow_scratch` (3.2 MB: counters, 128 x 4096 FP32 y, 128 x 256 partials, 128 x 4096 BF16 inter).

### Design (what is the same as the public tiny builds, what is new)

- Same structure as tiny/tiny2/mid: one persistent CTA per SM, unit = 16 rows x full K, 8 mma.sync m16n8k16 compute
  warps (warp w owns K 512w..512w+511 with x in registers) + 1 helper warp (TMA, cross-warp sums, epilogues), first
  units issued before any CTA-wide barrier, jobs of <= 8 tokens (an expert with more is split and re-streams its
  weights), no split-K across CTAs, no grid barrier.
- New: the unit is gathered from the WGS bank by TMA tensor maps (5-D box 128 x u32 / wp / 4 lg / q / 16 stages for
  the 32 KB of codes, one 4-D box for plain scales or two for SC6). 2-3 TMA instructions per 36 KB unit. The bank's
  per-warp words are the mma.sync A fragments, so no re-layout and no second copy exist.
- New: KPERM3 consumption: per stage one 8-byte (or SC6 4 + 2 byte) scale load builds the 4 scale pairs once
  (identical decode to the base's `wgs_seg`); x / inter held in KPERM3 lane order (lane t: K 64t..64t+63 of each stage).
- New: slot released right after the words are in registers (full `fence.proxy.async.shared::cta`, compiled
  `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`, then `__syncwarp`, lane-0 arrive), so the refill overlaps the unit's math.
- New: phase-B readiness per job (`doneA`) and final readiness per job (`doneB`) with release/acquire counters and a
  launch-parity double set (the other parity is zeroed by the running launch); the final pass is column-parallel
  (token x 512 columns over all CTAs); each route's sum of squares is a fixed-order sum of per-16-column partials
  written by the phase-B epilogue (B4FIN-style). No float atomics anywhere; output is bit-deterministic.
- Numerics as the base: FP32 accumulation, gate/up BF16 before SiLU, BF16 SiLU product, GEMM2 BF16 x BF16(1 + w) in
  FP32, FP32 y / norm, BF16 output. Inter stored in logical column order (colmap of the KPERM3 row order).
- PDL-ready for the decode embedders: barrier init and descriptor prefetch before `griddepcontrol.wait`, every global
  read after it, `launch_dependents` after the units; `okc_set_pdl(1)` adds the attribute (cooperative always).

### Evidence (MEASURED, local RTX 5070 Ti sm_120 unless marked; not H200)

- `local_sow_test.py` -> `local/local_sow_test_v1.json`: three scale regimes (sc6 = judge-like weights, prmt = wide
  scales, lut = bytes outside the PRMT range incl. subnormal/zero), 64 cases each: M = 1..16 normal + skewed (outlier
  channels, hot experts), empty-local, hot (8 experts x M tokens: split jobs at M > 8), one-hot, last-expert slots.
  All pass the judge's `reference.check_implementation`; worst rel-L2 vs the FP32 reference 4.69e-3 (bound 1.5e-2);
  vs an exact-semantics emulation (`emulate`, BF16 boundaries) <= 9.1e-4; two consecutive launches (both parities)
  bit-identical; 384 queued CUDA-graph replays with changing inputs per regime bit-identical to eager.
- PDL: graph of producer kernels (trigger first, spin, then write the inputs) -> SOW with the PDL attribute:
  72 replays per regime, 0 mismatches. Controls (`local/pdl_negative_control.py`): with the cooperative attribute
  this driver never launched early (waits removed: 0/24 differ); without it, waits removed -> 7/24 differ,
  waits kept -> 0/24. So the wait placement is validated under real early launch.
- Soak tool, quick: `local/soak_local_noclone.py` (h200/soak2000/soak.py with two documented edits: repo path,
  `clone_weights=False`, because 2 x 7.25 GB of MoE weights do not fit the 16 GB card) on the fixture, shapes bs1 and
  bs8, judge weights: SMOKE_PASS, 200 queued replays each, 0 mismatches, max rel-L2 vs synced 0, 15 empty-local
  exact-zero checks each (`local/soak_sow8_v1_quick.{log,summary.json}`). Not the mandatory soak.
- sm_90a compile (judge nvcc 13.0, `compile_sow_v1.py` adapter, `compile_sow_v1.preflight.{log,json}`): PASS.
  SOW sc6 / prmt / lut: regs 149 / 156 / 155, spill 0/0, stack 0, instr 2268 / 2203 / 2406 (the WGS kernel: 24,587),
  lda 0, war 0, 1 CTA/SM. `cand_sow8_v1.preflight.{log,json}`: PASS, WGS builds identical to the base.

### Expected effect (CLAIMED)

bs1 about 25-27 us (base 39.82), bs8 about 64-68 us (base 72.46), every other scored shape unchanged (same WGS
module, same dispatch). Basis: same structure as c1b's tiny / tiny2 builds (judge 25.08 / 66.24 us); c1b's bs1
includes the TG two-group order (about 0.7-0.9 us, not in SOW v1); SOW streams 2.8 % fewer bytes (SC6); the
tensor-map gather cost on H200 is unmeasured. Using T3's calculation, about 2.35x on the MoE board if both land.

### Not done / risks

- Nothing ran on an H200: NS = 3 ring and grid 132 are only compiled (local runs used NS = 2, grid 70; the ring and
  split arithmetic are generic in both). No H200 timing, no 2,000-replay soak (required before a submit: async
  copies + mbarriers + cross-CTA counters), no review yet (the check needs one other-vendor quick review).
- If bs8 regresses: SOW_MAX_M = 4 is a one-constant change. If bs1 lands but bs8 does not, keep both shapes split.
- Next levers (not built): TG two-group order at M <= 4 (c1b measured bs1 0.966-0.977), helper refill ahead of the
  epilogue, NS = 4.

### Decode port (drop-in at M <= 8; both files call `ext.okc_run(state["ma_w"], state["ma_scratch"], xm, lids, wts, m, 0, 32, state["nsm"])`)

1. Add `SOW_SRC` and a builder that compiles it with the layer's scale suffix: trx `cand_trx_p2.py` holds a plain
   KPERM3 bank (`_wgs_copy` without SC6) with PRMT suffix -> `-DOKC_PRMTSC=1`; keell `cand_keell_p3.py` uses
   `_MA_SC6W` -> add `-DOKC_SC6W=1` when the bank was packed SC6. The launcher checks the bank size against the
   build's regime and fails closed on a mismatch.
2. In prepare: `st["sow"] = _SowRun(ext, _sow_scratch(dev))` where `_SowRun.okc_run(w, scratch, *a)` forwards to
   `ext.okc_run(w, self.scratch, *a)` and `okc_set_pdl` forwards too, so the four call sites stay unchanged.
3. In `_moe(T, state)`: return `state["sow"]` when `T <= 8` (before the tiny/mid/b4/main choices). `lids` are
   already local (`lo = 0`, `nloc = 32`); `ma_w[2] / [5] / [7] / [12] / [13]` are exactly what SOW reads.
4. Decode PDL: keep `ext.okc_set_pdl(1 if _pdl(T) else 0)`; SOW honours it (validated above).

## (e) Decode drop-ins (2026-11-02 12:26 UTC; generator `make_decode_sow.py`, md5 `8c418e51…`)

Both decode files: parent byte for byte (header comment after line 1, nothing removed) + one appended block: `SOW_SRC`
(byte-identical kernel to `cand_sow8_v1.py`), `_sow_ext` (own `load_inline`, layer regime), `_SowRun` (the agent
`okc_run` / `okc_set_pdl` contract with SOW's own scratch, so the four call sites stay unchanged), `_sow_install`
(after the parent's whole prepare and tuning; only when the layer holds the WGS bank; bank size decides plain vs SC6),
and wrappers of the final `_moe(M, state)` (T <= 8 -> SOW) and final `prepare`. Every decode MoE launch goes through
`_moe(T, state)` (checked: trx 4 sites; keell p3 5 sites incl. the gle path).

| drop-in | md5 | parent (md5) | bank regime | status |
|---|---|---|---|---|
| `decode_layer/pubbase_20261102/trx/cand_trx_p2_sow.py` | `0b3ba952787dd4547f33715d991f94dc` | `cand_trx_p2.py` (`05cad7d2`, judge 6c27b109 2.0419x) | plain KPERM3 + PRMT | local PASS, preflight PASS |
| `decode_layer/pubbase_20261102/keell/cand_keell_p3_sow.py` | `e3c3e1ffe4c1778370b986074bd67ca1` | `cand_keell_p3.py` (`fd7092e0`) | SC6 + PRMT (`ma_sc6`) | local PASS, preflight PASS (size trim, below) |

trx evidence (MEASURED):
- `local_decode_sow_test.py --files trx` (`local/local_decode_sow_test_trx.json`, sm_120): the file's own `_ma_prepare`
  bank is byte-identical to the MoE base packer (so every MoE-side SOW test transfers); `_moe(T, st)` returns SOW for
  T = 1..8 and the parent for T = 9, 16, 32, 128; 40 decode-shaped cases (local ids / -1, lo = 0, per-expert global
  scales, normal / skewed / empty-local / hot / one-hot, M = 1..8): all pass the MoE reference check, worst rel-L2
  4.63e-3 vs reference, 5.93e-4 vs exact emulation; 240 queued graph replays and 160 PDL early-launch replays
  bit-identical to eager.
- sm_90a (judge nvcc 13.0): `cand_trx_p2_sow.py` vs parent PASS, "device code IDENTICAL (94 kernels)"
  (`trx/cand_trx_p2_sow.preflight.{log,json}`); SOW built by the file's own `_sow_ext` (`trx/compile_sow_trx_p2.py`):
  PASS, regs 156, spill 0/0, stack 0, lda 0, war 0, instr 2203 (= the MoE candidate's PRMT build).

Expected decode effect (CLAIMED): the MoE share of d1 / v1 drops by about the MoE-board bs1 / bs8 gains (about 13-15
us at T = 1, 4-8 us at T = 8) since the MoE sits between the router and the unpooler; T >= 16 unchanged. Prepare:
+1 SOW compile (about 10-20 s serial) on top of the parent.
Gates: compile-only on sm_90a; not reviewed; the 2,000-replay H200 soak is required before a submit.

keell evidence (MEASURED) and the size trim:
- The 1,000,000-byte file limit (dev/tools/preflight.py ONE_MB): the parent is 993,850 bytes, the SOW block about
  37 KB, so the append-only drop-in (1,030,643 bytes) FAILED the size check. `cand_keell_p3_sow.py` therefore also
  drops one dead 141 KB line, the inline helper-warp-zero twin source of the skinny MoE builds
  (`_MA_ALT_SRCS["moe_helper0"]`), comments out the one import-time `_df_patch` call that reads it, and sets
  `MOE_TINY_DEFINES = MOE_TINY2_DEFINES = MOE_MID_DEFINES = ()` at the end (B3). Reachability: p3's active entry
  points (its last `prepare`, standalone, and its last `_moe`, main / b4 only) never build tiny / tiny2 / mid; those
  were reachable only from the superseded prepare chain and the older `_moe` versions. Result 889,986 bytes.
- `local_decode_sow_test.py --files keell` (`local/local_decode_sow_test_keell.json`): imports the trimmed file (all
  module-level code runs), its own `_ma_prepare` SC6 bank byte-identical to the MoE base packer, dispatch T = 1..8 ->
  SOW and 9 / 16 / 32 / 128 -> parent, 40 decode-shaped cases pass (worst 4.79e-3 vs reference, 5.95e-4 vs
  emulation), 240 queued + 160 PDL replays bit-identical.
- sm_90a: drop-in vs parent PASS, size 889,986, 88 kernels identical (att7, moe_main, bfp); notes only: moe_tiny /
  moe_tiny2 / moe_mid built only in the parent (`keell/cand_keell_p3_sow.preflight.{log,json}`). SOW via the file's
  own `_sow_ext` (`keell/compile_sow_keell_p3.py`): PASS, regs 149, spill 0/0, stack 0, lda 0, war 0, instr 2268
  (= the MoE candidate's SC6 build).
- Review note: the trim touches p3 under Kimi's delta review only by removing the dead skinny-build source; if p3
  changes, regenerate with `make_decode_sow.py` (it asserts the parent md5 and both anchors).

## bs8 diagnosis and dispatch fix (2026-11-02 13:00 UTC)

MEASURED (judge d311b8ff, cand_sow8_v1, 2.1921x): bs1 29.93 us (ratio 2.594 vs base 2.010), bs8 84.20 us (ratio 1.792 vs
base 1.966); profiled kernel 26.9 / 68.6 us. Expected distinct local experts per M under the reference routing
(simulated, 400 draws, MEASURED): 2.53 3.90 4.81 5.78 6.53 7.38 7.90 8.48 for M = 1..8; no expert above 8 tokens.
Model on a common SGLang time (CLAIMED fit of two judge points per kernel): WGS 24.2 us + 5.95 us per expert, SOW
8.5 us + 8.66 us per expert. SOW's fixed cost is small; its per-expert cost is the problem: 1.49 us per unit per CTA
against 1.25 us at a 3.8 TB/s stream, i.e. SOW streams at about 3.2 TB/s effective. So the per-job phase-B waits and
the final pass (fixed costs) are not the bs8 problem. Leading hypothesis (not measured): the 16-row unit gather
(64 x 512 B code rows + 16-32 scale rows per unit, the 4 sibling blocks touching the same DRAM rows about 1.3 us apart)
completes later than the contiguous 36 KB stages WGS / tiny read, so 3 units in flight per SM are latency-bound.
Cheapest tests (not run): local TMA microbench box gather vs contiguous bulk; a judge check of SOW with NS = 5 at
M = 8. No TMA microbench was run (p3_sow2 had priority). Dispatch fix: SOW at T <= 3 (`make_dispatch_fix.py`):
`cand_sow1_v1.py` 01f24702, `trx/cand_trx_p2_sowle3.py` 28d6579a, `keell/cand_keell_p3_sowle3.py` abdffa6c.

## p3_sow2 (2026-11-02 13:36 UTC): `keell/cand_keell_p3_sow2.py` md5 a60ebd60e0ebb5f96bf2a3aa45cb5f0d, 895,419 bytes

Generator `make_p3_sow2.py` (parent cand_keell_p3_sow.py e3c3e1ff; exact-once patches, `--skip` drops any):
D (SOW T <= 3), iii-a/b/c (zero-tail gather buffer, no F.pad launches), A1-A7 (paired BF16 in ATT7), S1/S2 (SOW v2).

Per-patch SASS (nvcc 13.0 sm_90a, MEASURED):
- A1-A7: F2F.BF16.F32 per attention kernel 40-48 (q_len 1) and 88-120 (q_len 8) -> 0 in all 20 kernels; F2FP.BF16
  +20..+60; instructions within -8..+24. Registers: <1,0,13> 96 -> 102 (preflight WARN "5 -> 4 CTAs/SM" from registers
  alone; CLAIMED no effect: Smem<1,false> is about 58 KB, so shared memory allows 3 CTAs/SM before and after),
  <1,0,11> 131 -> 128. Identity: E1 / E2 exhaustive over 2^32 and block tests B2-B7 (2^24 inputs each), 0 mismatches
  (`att7_exact_test.py`, `local/att7_exact_test.out`).
- iii-a: host-only. bfp 66 kernels identical; narrow QKV (2) and gle o / fused pooler (4) kernels: identical SASS
  hashes (`keell/compile_dense_keell_p3_sow{,2}.preflight.json`). Inside the stock sk2 kernel N is only the output
  row stride; the launcher now passes out.stride(0) there (= N for every contiguous caller).
- iii-b/c: Python only. Not runnable locally (bfp sk2 is sm_90-only); same GEMM call as bfp__run_sk2, writing the
  layer's persistent [8, 8192] buffer; _boundary2 reads [1, T, 8192] with S = 1, nu = 8192 as it read the F.pad tensor.
- S1/S2 (SOW v2, SC6): regs 149 -> 146, instr 2268 -> 2533, F2F.BF16 10 -> 0, spill 0, lda 0, war 0.
- Preflight vs p3_sow: WARN only for the register-occupancy lint above; att7 changed (20), bfp + moe_main identical (68).
Local (sm_120): SOW v2 MoE suite all regimes PASS (`local/local_sow_test_v2.json`, identical error figures to v1);
p3_sow2's own path (`local/local_decode_sow_test_sow2.json`): SC6 bank byte-identical, dispatch T <= 3 -> SOW, 40
decode-shaped cases, 240 queued + 160 PDL replays bit-identical.

## L1 result (MEASURED, T3, MoE judge 42d1c49b): NS = 5 does not help bs8

`cand_sow8_ns5.py` (9a8dccbf) PASS 5/5, 2.1887x; bs8 85.58 us vs 84.20 with NS = 3, bs1 30.44 (noise vs 29.93). The ring
depth is not the bs8 limit; the gather-pattern hypothesis stands. SOW stays at T <= 3.

## p3_sow2 decode judge db023ebf (MEASURED by T3) and the T >= 16 question (2026-11-02 ~14:30 UTC)

PASS 13/13, 2.1194x. d16s 133.79 / v16s 252.66 / v16f 342.93 us were slower than p3_sow (128.42 / 242.54 / 332.97) although
SOW does not run at T >= 16. Read of the three keell profiles (p3 295ea48e, p3_sow 0b6a00ce, p3_sow2 db023ebf) and the
trx pair (6c27b109, ce05f414):
- Per-kernel spans at d16s are flat: total 142.0 / 141.4 / 142.4 us, every kernel within +-1.2 us (moe_fused 70.6 / 70.0 /
  70.9, attention 7.7 / 7.6 / 7.6). The +5.4 us scored difference is not in any kernel. At v16s / v16f only moe_fused
  moves (145.1 / 163.7 / 155.9 and 144.9 / 155.3 / 165.6, same SASS), non-monotonic with the scored times (p3_sow had the
  slowest profiled MoE at v16s and the fastest scored v16s): profile noise. d32s moe_fused 66.5 / 89.6 / 102.1 while the
  scored d32s is flat (151.3 / 149.0 / 151.6).
- Same-code swings of this size exist: p3 -> p3_sow (identical T >= 16 device code, same SOW attach) moved the per-shape
  speedup ratio by +3.4 % (d16s), +5.0 % (d32f), +2.6 % (v16s); p3_sow -> p3_sow2 moved it by -4.6 % (d16s), -2.7 % (v16s),
  -1.9 % (v16f). Noise ledger: identical code swings +-2..15 % per shape.
- trx p2 -> p2_sow is common mode: SGLang's reference moved with ours (d16s 256.5 -> 269.2, v16s 506.4 -> 544.3, v32s
  666.5 -> 739.4); the per-shape ratios at T >= 16 are equal or better (d16s 1.989 -> 2.001, v16s 2.123 -> 2.153).
- Allocation hypothesis: p3_sow carried the same SOW module and the same 3.2 MB SOW scratch and showed no T >= 16 loss
  (ratios at or above p3), so the SOW attach is not sufficient for it. p3_sow -> p3_sow2 differs at T >= 16 only by the
  ATT7 attention rewrite (profiled attention spans unchanged within 0.2 us except d16f +2.0) and one 128 KB buffer.
- Verdict: most likely judge noise (placement), not a SOW effect. If T3 still wants to rule allocation out cheaply: size
  SOW's scratch for T <= 3 (24 routes: 0.6 MB instead of 3.2 MB; host-side offsets and _sow_scratch only) as a separate
  patch in a later file; I would not spend a check on it alone. Board impact of the swing: p3_sow2 with p3_sow's T >= 16
  own times would model 2.1443 instead of 2.1194.

## L2 = p3_sow3 (2026-11-02 14:40 UTC): `keell/cand_keell_p3_sow3.py` md5 5364115c3a5386315ac479f953872fe9, 916,827 B

Generator `make_p3_sow3.py`: parent p3_sow2 (a60ebd60) + ONE exact-once patch L2 (`--skip L2` gives the parent + header).
At T <= 3 the `_graft_route` launch is folded into SOW's prologue ("route mode", `okc_run_route`, template
`sow_kernel<true>`); everything else, incl. the plain SOW kernel, is unchanged.
- Warps: compute warps 0..T-1 route one token each (sigmoid, + bias, 8 rounds of redux.sync max key / min expert index,
  weights, local ids) and `bar.arrive 3` to the helper; warps T..2T-1 normalize one pooled row each into shared memory
  (phase A reads x from there); the helper waits only for the routing (`bar.sync 3`) before its tables and first issue.
  Bias and the g lines (L1 prefetch) are read before griddepcontrol.wait (weights); pooled, logits, local_start after.
  CTA 0 writes the global ids to the layer's `ids` output. No new async copies, mbarriers or atomics.
- Exactness target: Triton 3.8's sm_90 build of THIS call. Correction found on the way: my earlier sm_90 dump compiled
  without the JIT's pointer-alignment specialization (scalar layout); `route/dump_graft_route_sm90_jit.py` compiles through
  the JIT path with the decode call's arguments (tt.divisibility 16, 8 BF16 / 4 FP32 per thread). Its kind-0 tree is H90
  = balanced tree over fma(x_2i, x_2i, x_2i+1^2), x_n = element 256 (n >> 3) + 8 lane + (n & 7), butterfly 16..1; the
  sm_120 build's tree is H120 (two interleaved f32x2 sub-trees) (`route/ptx_dag.py`, both hypotheses checked against the
  parsed PTX DAGs). SASS of Triton's sm_90 build: ptxas folds div.full(S, 4096) + 1e-5 into FFMA(S, 2^-12, 1e-5) (sm_120
  too), the gain is HADD2.BF16 (bf16(1 + g)), sel = FADD after the div. Route mode uses FFMA(S, 2^-12, 1e-5),
  rsqrt.approx.ftz, ex2.approx.f32, div.full.f32 and _rn intrinsics (no contraction).
- SASS (judge nvcc 13.0.88, MEASURED, `route/sass_compare_sm90.txt`): ex2 expansion, weight division expansion, norm tail
  identical in form to Triton's. Sigmoid div.full(1, d): Triton's ptxas 12.9 dropped the |d| / subnormal checks (d >= 1),
  ptxas 13.0 keeps them; for every reachable d (>= 1, inf, NaN) both compute rcp(d') * s with the same d', s. FFMA count
  route - plain = 65 = 64 tree pairs + the tail FFMA (no other contraction).
- Builds (MEASURED): plain `sow_kernel<false>` SASS byte-identical to p3_sow2's `sow_kernel` (2,576 instructions, nvcc
  13.0.88; also 13.4). Route kernel 168 regs (the 288-thread cap: 9 warps on 4 SMSPs), spill 0, stack 0, lda 0, war 0, 5,122
  instr (first version spilled 360 B: g preloaded in 64 registers + f[64]; fixed by a depth-first tree and an L1 prefetch).
  Drop-in preflight vs p3_sow2: PASS, size 916,827, device code IDENTICAL (88 kernels).
- Local identity (sm_120, MEASURED, `local_route_test.py` -> `local/local_route_test.json`): 81 cases (M = 1..3; normal,
  ties, all-equal, bias-only ties, +-0, extreme magnitudes, empty-local, all-local, odd local_start; 3 seeds):
  I1 route mode built with the sm_120 tree vs the real Triton `_graft_route` of the file: ids, weights, local ids, x
  bitwise, 0 failures. I2 the H200 build (tree 90): ids / weights / local ids vs Triton bitwise, x vs an emulator generated
  mechanically from Triton's sm_90 PTX DAG bitwise, 0 failures; E0 the same generator on this GPU's PTX reproduces Triton's x
  bitwise (0 failures). I3 MoE output of route mode == plain SOW with the reference routing, bitwise (0 failures).
  The H200 build's x differs from this GPU's Triton x in 4 elements over all cases (expected: other sum order).
  `route/tree_exact_test.py`: rt_sumsq (cut from the generated file) vs both PTX DAGs on 4 x 4,194,304 lanes: 0 mismatches
  for tree 90 and tree 120; control (90 tree vs 120 DAG) differs in 33-40 % of lanes, so the test sees order errors.
  G1: bf16(1 + g) via FP32 add + RN == BF16 add for all 65,536 patterns (254 NaN skipped).
  Replays (tree 90): 648 queued CUDA-graph replays and 324 PDL early-launch replays (producer writes logits / pooled late),
  outputs and ids bit-identical to eager. Glue: `_graft_after_attention` with SOW_RT on vs off (stubs around the branch):
  same MoE output and ids bitwise in 12 cases, `_graft_route` launched 1 / 0 times; `_sow_rt_ok` rejects T = 4, no SOW,
  Marlin, BF16 logits, FP32 pooled, BF16 bias, int64 local_start, strided logits.
  Plain path regression (`local_decode_sow_test.py --files keell_sow3`): bank equal, dispatch, 40 cases, 240 + 160 replays.
  Caveat (as before): cooperative launches never start early on this driver, so the PDL replays show correctness under the
  attribute, not an early-start race test.
- CLAIMED effect: the `_graft_route` kernel (profiled 3.1 / 3.2 us at d1s / d1f in db023ebf, incl. its PDL wait) leaves
  the T = 1 critical path; SOW's helper waits instead for the top-8 (~0.4 us after the logits load). About -1.5 to -2.5 us
  at d1s and d1f, nothing else (v1 is T = 8: Triton route + WGS, unchanged). Board model on db023ebf's table: 2.1195 ->
  2.126-2.131 (+0.3..+0.5 %), i.e. below the 1 % decode noise band for a single check.
- Gates still open: G3 review (other vendor); the soak before any submit (launch order changes: one kernel fewer at T <= 3).

## C1 = p3_sow4 (2026-11-02 ~14:58 UTC): `keell/cand_keell_p3_sow4.py` md5 6569952dcc98bd7e921642b0a7be9949, 917,277 B

Generator `make_p3_sow4.py`: parent p3_sow3 (5364115c) + one exact-once patch C1: the final `_moe` picks the WGS b4
build (OKC_B4FIN, single-pass column-parallel final) at 4 <= T <= 32 (was 16 < T <= 32). Design: WGS_FIXEDCOST_NOTE.md.
- Confirmed (source): b4's sum-of-squares partials are built from the value it stores in ybuf,
  bf16(GEMM2 * global scale) * bf16(1 + w) in FP32 (decode file, wgs_epi_tile B4FIN block), i.e. the BF16 GEMM2 boundary
  is kept (not the upstream variant the KB flags); the final is sum_s w_s * rsqrt(ss / 4096 + 1e-8) * y_s as in main.
- Confirmed (source + test): b4 = MOE_DEFINES (-DOKC_WGS=1) + -DOKC_B4FIN=1; below OKC_BIGM = 64 the launcher always
  runs moe_fused<false> of that build, which requires the WGS bank (w.size() > 13) and reads only w[12] / w[13]; the
  skinny / fat paths are compiled out under OKC_WGS. b4's own TORCH_CHECK admits M <= 32 (M * 8 <= EMAX - 64 = 3008).
  The b4 module is already built at every prepare (`_moe(32, st)`); no new build.
- Dispatch test (`c1_dispatch_test.py`, the file's own _moe chain, build stubbed): only T = 4..16 change main -> b4,
  with and without SOW; T <= 3 stays SOW (or main without SOW), T >= 33 stays main; every T in the WGS family.
- Preflight vs p3_sow3: PASS, device code IDENTICAL (88 kernels). b4 build through the file's own _ma_ext
  (`compile_b4_keell_p3_sow4.py`, SC6 + PRMT): PASS, regs 96, spill 0, stack 0, lda 32, war 2, instr 27,450; the main
  build in the same preflight has lda 32 / war 2 too (same kernel family, judge-validated at T <= 16).
- Not runnable locally (wgmma, sm_90a only); the judge check is the A/B. CLAIMED -1.0 to -1.5 us per MoE call at T = 8 /
  16 (v1s, v1f, d16s, d16f). Soak before a submit (another build runs at v1 / d16).

## L2 judge result and verdict (2026-11-02 ~15:10 UTC)

MEASURED (T3, judge def91bed, p3_sow3 = p3_sow2 + L2): PASS, 2.0858x vs p3_sow2's 2.1194x. d1s 86.48 / d1f 94.03 vs
78.14 / 88.48; v1s 118.41 vs 113.55 with identical code at T = 8.
Read of the two profiles (`keell/profiles/*db023ebf*`, `*def91bed*`):
- SGLang's paired baseline is flat at d1 (170-186 us), so this is not common-mode node speed.
- Kernel spans at d1: route kernel gone (3.1 / 3.2 us), sow_kernel<true> 37.3 / 38.5 vs 36.5 / 36.4; span sum -2.0 / -1.3 us.
- Run distributions (60 runs): d1f shifted whole, min 90.2 vs 85.2, p25 93.2 vs 86.5. d1s bimodal: p3_sow3's best run
  74.4 us is 2.7 us faster than p3_sow2's best (77.1), but p05 83.9 vs 77.6 (95 % of runs in the slow mode).
- The same two runs moved identical-code minima by +-5-6 us (v1s +5.4, v1f -6.3), and "span sum - wall median" swings
  by 5-30 us for identical code (v1s 11.5 vs 18.0, d16s 8.6 vs 3.0, d32f 56.2 vs 26.3). One draw cannot separate a
  structural d1 cause from draw noise; no timestamps in the judge artifacts.
- Desk mechanism (CLAIMED): SOW is cooperative and cannot co-reside with the pooler+router kernel (sk2 gle, ~200 KB smem
  per CTA; the unpooler sk2 ~118 KB+, also not co-resident with SOW in either file), so in BOTH files SOW starts only after
  that kernel drains. In p3_sow2 the small Triton route kernel (PDL-launched early, co-resident) did its top-8 while SOW's
  cooperative launch was under way, i.e. mostly hidden. Route mode puts the top-8 (logits L2 load + 8 redux rounds, plus
  a long unrolled prologue fetched from a cold instruction cache: 5,122 vs 2,576 SASS instructions) on SOW's critical
  path before the first weight issue. Expected L2 effect therefore about 0 to +1-2 us (a loss), not the -2 us I
  claimed; the rest of the measured +5.5..8.3 us is most likely draw noise.
- Verdict: drop L2. Base C1 / C2 on p3_sow2. A box nsys pass of d1 (p3_sow2 vs p3_sow3: pooler end -> first weight
  issue) would settle it in minutes if ever needed; not needed for the deadline (L2's best case was +0.4 %).
- Lesson for C2: keep any new prologue code on a cooperative kernel's critical path compact (cold i-cache).

## C1 on p3_sow2 = p3_sow4b: `keell/cand_keell_p3_sow4b.py` md5 e561aaf435a21443cf14ff5c2bfb2474, 895,875 B

Generator `make_p3_sow4b.py` (imports the C1 patch text of make_p3_sow4.py; parent p3_sow2 a60ebd60). Diff vs p3_sow2:
3 header lines + the C1 dispatch line (+ comment). Dispatch test (`c1_dispatch_test.py cand_keell_p3_sow2
cand_keell_p3_sow4b`): only T = 4..16 change main -> b4, with and without SOW. Preflight vs p3_sow2: PASS, device code
IDENTICAL (88 kernels). b4 build lints as in p3_sow4 (same MoE source and defines: regs 96, spill 0, lda 32, war 2).

## C2 = p3_sow5 (2026-11-02 ~15:35 UTC): `keell/cand_keell_p3_sow5.py` md5 4e4c9541bdf50fb8f78a99012efc4465, 908,454 B

Generator `make_p3_sow5.py`: parent p3_sow4b (e561aaf4) + one exact-once patch C2. `OKC_WGSEI` is compiled only into the
WGS b4 build (`_moe`: b4 defines + `-DOKC_WGSEI=1`; b4 runs 4 <= T <= 32 since C1) and is active only at p.M <= 16 (shape
gate; T = 17..32 run b4's old logic). Every C2 edit is under `#if OKC_WGSEI` with the original text in `#else`, so the
main build's source is unchanged after preprocessing.
- Early weights: right after griddepcontrol.wait the weight-producer warp initializes the weight-ring barriers (0..5;
  tid 0 then initializes only the x barriers 6..11), runs `wgs_ei_plan` (its own routing pass: per-expert counts by
  __match_any, fat jobs first then skinny in expert order as route(), wgs_ranges' 32-bit cost prefix and stage_at,
  wgs_split's REORD start, wgs_wproducer's order) and issues its first 2 phase-A stages with exactly wgs_wproducer's copy.
  The main loop then re-derives those stages from the shared ranges: `__trap()` if the plan names more stages than the
  range holds, or if a stage or its expert (S.jE) differs; otherwise it skips them (same slot / phase bookkeeping).
  SASS (judge nvcc 13.0.88): CALL wgs_ei_plan, 2 x UBLKCP, then BAR.SYNC 2 (the join), then the loop's UBLKCP;
  both checks are BPT.TRAP.
- Direct x (C2x): the whole x-producer warp builds phase A's x tiles from p.x (`wgs_ei_xtile`: xA's per-stage
  [n-tile][k8 group][row][16 B] layout with wgs_gather's KPERM3 words, padding rows zero; 8-row batches, loads before
  stores), each lane fence.proxy.async.shared::cta, __syncwarp, lane 0 one plain arrive on the x-full barrier; every lane
  waits on the x-empty barrier before writing (consumers still release after their last wgmma of the slot retired).
  The consumers skip wgs_gather; nothing waits on xready in phase A. Phase B (xB by TMA after doneAs) is unchanged.
  No new atomics.
- Lints: b4 build with C2 (`compile_b4_keell_p3_sow5.py`, SC6 + PRMT): regs 96, spill 0, stack 0, lda 32, war 2,
  instr 28,635 (base b4: 96 / 0 / 0 / 32 / 2 / 27,450). A first version had war 3: the main loop's S.jE load landed in
  the expect_tx arrive's basic block (a read of the routing table while arming a FULL barrier: not a slot release, no
  hazard); reading the expert once before the waits restored war 2.
- Local tests (`local_c2_test.py` -> `local/local_c2_test.json`, sm_120, everything under test cut VERBATIM from the
  generated file: route(), wgs_ranges / wgs_stage_at / wgs_cost / wgs_split, the jrow scan, wgs_gather, wgs_ei_plan,
  wgs_ei_xtile; tested file md5 4e4c9541):
  P1 early plan vs the real path (route() + wgs_ranges + wgs_wproducer's first stages and S.jE) over M = 1..16 x 8
  routing classes (uniform, empty, all-local, one / two hot experts, fat 9..16-token expert, Zipf, repeated ids) x
  decode local ids (-1 = other GPU) and global ids with lo in {0, 32, 224, 5, 250} x G in {132, 1, 2, 3, 7, 64, 70, 131,
  133}: 6,912 cases, 417,024 CTAs, trap condition (plan != real path, incl. stage count) 0 times; independent Python
  transcription 0 mismatches; CTAs by early-stage count {0: 94,482 (empty routings), 2: 322,542}; 81,993 CTAs with a
  fat job. P2 direct x vs the gather: 38,480 (job, K stage) tiles, 2,850,304 real-row 16 B chunks bitwise equal to the
  block the x producer copies from xA, padding rows all zero.
- Preflight vs p3_sow4b: PASS, size 908,454, device code IDENTICAL (88 kernels, incl. the main WGS build: C2 is
  confined to the b4 build by the #if guards).
- Trap: BPT.TRAP aborts the whole cooperative grid; the launch fails with a sticky error (cudaErrorLaunchFailure class),
  so the graph replay and every later CUDA call of the process fail: a failed judge run, never skipped work or silent
  output. P1 shows it is not reachable on these inputs.
- Not runnable locally (wgmma, sm_90a): the judge check is the A/B. Async rules: generic x stores -> proxy fence before
  the full-barrier arrive; consume-before-arrive unchanged; no new atomics; early TMA only into the CTA's own ring slots
  0 / 1, which no other agent touches before the join. The 2,000-replay soak (async / launch-order change) remains a
  submit gate.
- CLAIMED: weights requested at ~1-2 us instead of ~4.3 us after start (cold-i-cache plan ~0.5-1.5 us + ids load) and x
  no longer gating: -2.5 to -3.5 us per MoE call at T = 8 / 16 on top of C1's -1.0 to -1.5. Board model on db023ebf's
  table: C1 2.125-2.128, C1 + C2 2.138-2.147 (+0.9..1.3 % over p3_sow2's draw; stack10 row 2.1347, gate 2.1607).
  d32 (T = 32, b4 build, C2 inactive) has a different binary (+1,185 instructions in other paths): CLAIMED ~0 effect.

## Judge results for C1 (MEASURED by T3, 2026-11-02 ~15:4x UTC)

- p3_sow4 (C1 + L2, job 8a8d80d4): 2.1099. d1s 86.26 (a second slow d1 draw with L2: L2 stays dropped). C1 shapes:
  v1f 122.41, d16f 204.26.
- p3_sow4b (C1 without L2, job 39e82c36): 2.1175. d1s 78.30, d1f 86.89, v1s 117.59, v1f 125.71, d16s 130.68,
  d16f 208.45. d32f moved 278 -> 308 us on identical T = 32 code (large draw noise).
- Portable line: about 2.11-2.12 over three draws. C2 (p3_sow5, 4e4c9541) on p3_sow4b is the remaining lever.

## C2 judge result and diagnosis (2026-11-02 ~16:05 UTC): STOP

MEASURED (T3, judge 1cc20d77, p3_sow5): PASS, 2.0824x vs p3_sow4b 2.1175. Only the 4 C2 shapes moved: v1s 125.11
(+7.5 us), v1f 131.92 (+6.2), d16s 136.44 (+5.8), d16f 215.15 (+6.7); d1 and T >= 32 level (d32 runs the same b4 binary
with C2 inactive: 146.56 vs 154.77). Profile MoE spans vs 39e82c36: v1s 63.7 -> 69.9, v1f 64.5 -> 71.0, d16f 72.3 -> 75.5,
d16s 64.8 -> 64.2 (single profiled replays). Run distributions: v1s p25 116.9 -> 124.8, v1f p25 126.1 -> 132.5, min
+0.9 / +4.7; SGLang baselines level.
Diagnosis (desk, CLAIMED): the direct-x producer is synchronous per stage: wait for the slot, 4 LDG.32 per row (an L2
round trip that now competes with the weight stream), 8 STS.128 with a 32-way bank conflict, fence, arrive, then the next
stage. The old path issued one asynchronous TMA per stage and moved on (up to 3 in flight). A CTA consumes a phase-A
stage about every 1.25 us at T = 8; a loaded L2 round trip plus the store / fence is about 1.3-1.5 us, so phase A becomes
x-gated by about 0.1-0.25 us on each of its ~33 stages per CTA: +3..8 us, which matches. The early burst raises L2
latency at exactly that time. Not the cause: the cold-i-cache plan (it can only delay the early issue, at most to the
old time), the barrier split (nothing waits on the producer before the join), the +1,185 instructions (d32 runs the
same binary and did not regress; the consumer HGMMA path is unchanged).
Reduced variants: direct x only keeps the serialization and loses the upside (negative); early weights only keeps the
gather / xready / TMA x path, whose start is already x-gated (stamps: x lands 0.7 us after the weights) and which EG / ES
showed the burst delays (NOISE, first MMA later): expectation about 0. Verdict: STOP C2; p3_sow4b stays the portable
decode candidate. The only variant with a mechanism behind it (early weights + a pipelined or cp.async-based direct x) is
a new design with unverified latency / proxy behavior; low confidence it beats p3_sow4b by more than the noise.

## Overnight decision note (2026-11-02 ~16:05 UTC) and PT = p3_sow6

EV per lever on p3_sow4b (judge 39e82c36, 2.1175; board model on its table), CLAIMED:
| lever | mechanism | gain | P(real) | risk / effort | EV |
|---|---|---|---|---|---|
| PT: producer-side launch_dependents in SOW (helper, after the last unit issue) and WGS b4 (weight producer, after the last stage issue) | the PDL sk2 unpooler is placed on SMs that MoE CTAs have left (phase-B end spread) and prefetches all of its weight stages (at T <= 8: P = 4 = every stage) before its wait | -0.5..-1.0 us at the 8 shapes with an sk2 successor (d1, v1, d16, d32): board 2.123-2.129 (+0.27..0.55 %) | ~0.6 | low (dependents read only immutable weights / ptab and own smem before the wait; at worst it reorders DRAM bytes); ~2 h | ~+0.2-0.3 % |
| C2v2: early weights + staged / pipelined direct x | removes C2's per-stage x round trip | -2.5..-3.5 us at v1 / d16 (+0.6..0.9 %) | ~0.3 (the early-weight premise is unverified) | medium-high; 5-7 h | ~0 |
| early weights only | start stays x-gated (stamps; EG / ES) | ~0 | | | ~0 |
Chosen: PT. Its gain is below the 1 % decode noise band: one check cannot confirm it.

`keell/cand_keell_p3_sow6.py` md5 68f7db0ff4729299fe171d0c05437820, 897,187 B. Generator `make_p3_sow6.py` (parent p3_sow4b
e561aaf4, one exact-once patch PT). SOW: helper lane 0 executes griddepcontrol.launch_dependents right after the CTA's last
issue_unit (or after the initial issues when N <= NS); the old tid-0 trigger after the unit loop stays (the first trigger
of a CTA counts). WGS: OKC_WGSPT (b4 defines only; main build unchanged) makes the weight producer's lane 0 trigger after
its last stage issue; the old trigger after phase B stays. sk2 pre-wait audit (source): tensormap prefetch (kernel
parameter), own barrier inits, weight stage copies and the escape table (both written at prepare), own smem zeroing; x
and every output only after griddepcontrol.wait.
Builds (judge nvcc 13.0.88): b4 PT regs 96, spill 0, lda 32, war 2, instr 27,451 (+1); SOW PT regs 146, spill 0, lda 0,
war 0, instr 2,537 (+4).
Preflight vs p3_sow4b: PASS, device code IDENTICAL (88 kernels; the main WGS build unchanged).
Local (MEASURED, sm_120, SOW NS = 1; `local_pt_test.py` -> `local/local_pt_test.json`): SOW of p3_sow4b (old trigger)
and of p3_sow6 (PT) as the primary of a PDL dependent in CUDA graphs with changing inputs, M = 1..3, 150 replays each:
dependent with griddepcontrol.wait 0 / 150 mismatches for every M and both files; control without the wait 120 / 150
(the 30 matches are the empty-local case, all-zero output), so the dependent really overlaps SOW. Window the dependent
is resident before SOW completes (globaltimer): old median 1.50 us (p10 0.29, p90 1.79), PT median 2.98 us (p10 0.48,
p90 3.39): PT starts the dependent about 1.5 us earlier. Decode SOW suite on p3_sow6 (`local_decode_sow_test.py --files
keell_sow6`): bank equal, dispatch, 40 cases (worst 4.77e-3 vs reference), 240 queued + 160 PDL replays bit-identical.
The WGS b4 trigger is sm_90a-only: compile evidence only.

## SOW at M = 4..8: design note (2026-11-02 ~16:50 UTC): STOP

New evidence (MEASURED, judge per-run data): every judge job draws its own case seed, so runs are not paired across
jobs and per-shape medians compare different routing draws (bs8 own times range 52-98 us inside one job). Inside a job
our per-run time tracks the paired SGLang per-run time at r = 0.985-0.996, so regressing own on SGLang compares files at
equal work (residual sd 1.1-2.4 us; sanity: at bs16, where cand_sow8_v1 and keell p run identical WGS code, the lines
agree within 0.5 us). MoE board, own (raw runs_ns) = a + b * sglang:
| file | bs8 slope b | bs8 at sglang 145 us | bs1 at sglang 75 us |
|---|---|---|---|
| WGS (keell p 1c51e51c) | 0.616 | 75.4 | 36.5 |
| SOW v1 (d311b8ff) | 0.794 | 81.5 | 26.3 |
| SOW NS5 (42d1c49b) | 0.786 | 82.9 | 25.2 |
| tiny2, old skinny layout (c1b 484c9891) | 0.661 | 67.3 | 22.8 |
Reading: SOW's fixed part is small (it wins bs1 by 10 us at equal work), but its cost per unit of work is 29 % above WGS
and 20 % above tiny2. tiny2 streamed the same 16-row x full-K units from a contiguous per-unit layout; SOW gathers them
from the WGS bank as 64 runs of 512 B (+ scale runs) spread over 16 stages 35 KB apart. NS5 changed nothing (slope
0.786), so it is the access pattern, not the ring depth. Reaching bs8 <= 70 us (median) needs the slope at about 0.72
(-9 %) with SOW's intercept; tiny2-like efficiency (0.661) would give about 61 us.
Options considered:
- 32-row units (wp pairs: 1 KB runs, 64 KB + scales per unit): NS must drop to 2 (smem), +16 accumulator registers on a
  146-register kernel capped at 168; expected slope gain a few % (512 B -> 1 KB runs), bs8 likely 74-80 us. Not >= 9 %
  with confidence.
- 64-row units (whole 8 KB piece per stage, 9 KB contiguous runs): the full unit is 144 KB, so the current "warp = K
  slice, whole unit resident" structure cannot double-buffer; it needs K streaming through a ring of stage segments with
  warps owning row blocks and x re-read per stage from shared memory: a new kernel close to WGS's structure (multi-day).
- CTA-to-unit ordering for sibling locality: already the case (a CTA's units are a contiguous r16 range, wp fastest).
- Split a unit's 16 stages over 2 CTAs + merge: halves per-CTA runs but keeps 512 B runs and adds a cross-CTA merge.
None is testable locally for the deciding quantity (HBM3 efficiency of the access pattern; the 5070 Ti is GDDR7).
Verdict: no convincing overnight lever; stop.

Decode files at equal work (same regression on the decode jobs, prediction at the pooled SGLang median; corr >= 0.92,
residual sd 1.0-1.6 us at v1s): v1s sow2 121.5 / sow4b (C1) 120.2 / sow5 (C2) 127.9 / sow6 (PT) 118.7; v1f 132.4 / 131.9 /
140.0 / 130.7. C2's +8 us is clear; PT about -1.1..-1.5 us vs C1 at v1 (consistent with its claim). d1 / d16 / d32
differences are inside their residual noise (sd 2.4-8 us; d16f / d32f barely correlate with SGLang).

## WGS Arm A (2026-11-02 ~23:05 UTC): built, ready for G3 review

`cand_wgs_armA.py` (md5 feadf4d1) = MoE-board portable WGS `pubbase_20261102/keell/cand_keell_p.py` (4e48974e, judge
1c51e51c 2.1337) + DAI (`make_wgs_armA.py`): a whole phase-A unit releases its doneA right after its xB stores instead of
behind the next segment's commit group 4. Same release code and fences; split units and phase B unchanged.
Preflight (MEASURED): OKC_WGSDAI=0 device code IDENTICAL to the parent; DAI=1 regs 96, spill 0, BAR +8, MEMBAR 179->177
(site merging; every release RED still behind MEMBAR.ALL.GPU). CLAIMED effect ~0 to slightly slower (bs128 +0.5..+1.3,
bs256 +0.7..+1.8 us): the deferred releases are not on phase B's critical path. Judge it with `equal_work_regress.py`
against 1c51e51c. Full note: `WGS_ARMA_NOTE.md`.

## Arm A judge result and the decode port v6 (2026-11-03 ~00:00 UTC)

MEASURED: MoE judge fdd88134 (cand_wgs_armA.py) 2.1570, PASS. Equal-work regression (`equal_work_regress.py`) against
all three judge draws that run the identical base WGS code at bs16-256 (1c51e51c, d311b8ff, 42d1c49b; bs1 / bs8 only
1c51e51c, the others run SOW there), armA - base at the mean SGLang point, us:
| bs | vs 1c51e51c | vs d311b8ff | vs 42d1c49b | A/A spread of the base draws |
|---|---|---|---|---|
| 1 | -0.46 | (SOW) | (SOW) | - |
| 8 | -0.98 | (SOW) | (SOW) | - |
| 16 | -1.87 | -1.52 | -0.64 | up to 1.20 |
| 32 | -0.76 | -1.12 | -0.25 | up to 0.91 |
| 128 | -2.91 | -2.86 | -2.01 | up to 0.87 |
| 256 | -1.00 | -0.90 | -0.43 | up to 0.51 (fit band 1.6) |
The fit's +-2 se band understates draw-to-draw variance (base vs base reaches -1.2 us at bs16). Beyond the A/A spread:
bs128 only (-2.0..-2.9). Nothing slower. My prediction (neutral / slower) was wrong.
Why (CLAIMED): the cost is the deferred flush's POSITION, not the publication time. In the base the kind-1 flush (bar.sync
3+wg, then MEMBAR.ALL.CTA + MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR + RED by thread 0) sits between commit groups 4 and 5 of
the next unit's first stage: inside the wgmma pipeline and before that stage's W-empty arrive (lg 3), so the warpgroup
stalls mid-stage and the weight producer's refill of that slot starts late. At the segment end (Arm A) wgmma is already
drained and the slot was freed. Gain per moved release; moved releases per CTA ~ whole phase-A units - 1: ~0 at bs1-32,
~1.5-2.5 at bs128, ~2.5-3.5 at bs256 (bs256 inside its wider noise). The upstream FCI sweep (3..7) never tried the
segment end; I extrapolated its "earlier is slower" wrongly.

Decode port `keell/cand_keell_p3_sow6_v6.py` (md5 1a515ea0, `make_p3_sow6_v6.py`): p3_sow6 + DAI in MOE_CUDA_SRC (both
WGS builds, main T >= 33 and b4 4 <= T <= 32). Preflight (MEASURED, nvcc 13.0.88): OKC_WGSDAI=0 main and b4 device
code IDENTICAL to p3_sow6; DAI=1 main and b4 regs 96, spill 0, war 2, lda 32, BAR +8, MEMBAR 179->177 (same site
merging as the MoE file: 45 release REDs, every one behind MEMBAR.ALL.GPU); whole file vs p3_sow6: 86 of 88 kernels
identical (attention 20, dense 66), only moe_fused<false/true> differ. Not runnable locally (sm_90a). Soak required
before any submit (async publication protocol).

## Arm B EV (2026-11-02 23:40 UTC): SKIP

`ARMB_EV_NOTE.md`: the half-slot benefit needs late-activation W-slot holding, which Arm A's result does not support (its
gain fits removing a mid-stage fence); Arm B adds a W-full wait + W-empty arrive per phase-B stage and 8 TMA issues
(~+0.5..+1.5 us per CTA at bs128/256, CLAIMED). EV ~0 to negative, below one check's resolution: skip. Leftover
"Arm A2" (phase-B MFIN kind-4 release at the segment end, same 10-line change): ~+0.2 % MoE board CLAIMED; not started.
