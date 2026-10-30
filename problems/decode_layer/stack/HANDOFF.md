# stack HANDOFF (Opus decode lane) — the ONE stacked decode candidate

## 09:20 UTC 10-29 — generator ready (CPU only; no box lines, per orchestrator)
- make_stack.py <o1b|o1c> [--no-rw] [--tg] [--finpf]: v2bw4 -> make_o1 -> make_rw -> Grok's make_tgport (4cc83714),
  prints the md5 chain. Edit sets are disjoint; make_tgport's code hunks on cand_rw_o1c are byte-identical to its hunks on
  v2bw4 (only the provenance header line differs).
- Built: cand_stack_rw_o1c_tgfinpf.py 85597fac (preflight vs cand_rw_o1c: PASS; MoE tiny 145 regs, no spill, the same
  SASS deltas as Grok's v2bw4 port: instr 5353 -> 5455, SYNCS.ARRIVE 14 -> 9), cand_stack_rw_o1b_tgfinpf.py dfd2a7f7
  (not preflighted).
- Not done (by instruction): localwarm, box lines. Pending verdicts: o1c (vs o1b), rw, Grok's TG / FINPF A/B.

## 09:42 UTC 10-29 — base = o1c; rw8 stack generated
- make_stack.py gains --rw8. cand_stack_rw8_o1c_tgfinpf.py 0dbaf9eb (o1c 8021de4b -> rw8 a5702a91 -> tg_port): preflight vs
  cand_rw8_o1c PASS.

## 09:52 UTC 10-29 — ONE batch queued (orchestrator: rw8 WARN accepted as structural)
- cand_rw8_o1c.py a5702a91, cand_stack_rw8_o1c_tgfinpf.py 0dbaf9eb (preflight PASS vs rw8), fallback
  cand_stack_o1c_tgfinpf.py b0d71a8f (preflight PASS vs o1c). make_stack.py 56d441e5, make_rw.py fe6c6312.
- stack_jobs.sh 923648b7 (gate | spans | ab | san x rw8 | stack8 | fb). 9 lines at the END of the queue; KernelLab note
  20261029-1050. ext_cache: rw8c_ + Grok's 5 _ur_ MoE dirs.
- Promotion: the stack whose A/B vs v2bw4 has paired CI low end > 1 %; then the orchestrator's reviews + okc check.

## 10:13 UTC 10-29 — batch results (MEASURED): **stack8 clears the target**
- Gates 0596 (rw8) / 0600 (stack8): GATE ALL OK, SOAK ALL OK, CHANGE SOAK ALL OK, SOAKS OK, guards OK; [np2rr] RR on,
  [o1] O1 on (12/114). stack8 = TG / FINPF's first sm_90 run: moe vs Marlin worst rel tiny 7.37e-03 (v2bw4 7.14e-03,
  o1 7.27e-03; other builds identical 5.6-5.7e-03), disabled [].
- Sanitizers 0599 / 0603 (T 1/2/3/5/8/12/16, all PASS rr=True): synccheck 0 errors on sk2_kernel and moe_fused; memcheck
  0 device errors (only the pre-existing Triton cuFuncSetAttribute host error). Census: _boundary1 only at grid 12 and 16
  (1 each), sk2 fused (544 thr) 7 = one per case, moe_fused 7, no _route_split.
- Spans 0597 (v2bw4 / o1c / rw8 / v2bw4): weighted o1c +0.76 %, rw8 +0.89 %; d1s 79.9 / 77.6 / 76.3, d16s 137.6 / 137.4 /
  138.0. 0601 (v2bw4 / o1c / stack8 / v2bw4): weighted o1c +0.82 %, stack8 +1.12 %; d1s 79.9 / 77.3 / 75.4, d1f 85.2 / 82.9 /
  81.1, v1s 102.8 / 100.6 / 100.2.
- A/B vs v2bw4 (6 blocks + A/A, abstat v2.1, paired A/A-corrected):
  - rw8 0598: REAL WIN 0.9904 [0.9878, 0.9931] (d1s 0.9532, d1f 0.9556, v1 0.982 / 0.984; d16s raw-only 1.0064)
  - **stack8 0602: REAL WIN 0.9875 [0.9857, 0.9892]** -> gain 1.25 %, CI low end 1.08 % > 1 %; d1s 0.9379, d1f 0.9406,
    v1f 0.9824, v1s 0.9812; no Holm-significant loss (raw-only 1.002-1.003 at d16 / d32s)
  - fb 0604: REAL WIN 0.9906 [0.9892, 0.9920] (CI low 0.80 %)
- PROMOTE: stack/cand_stack_rw8_o1c_tgfinpf.py md5 0dbaf9eb25cf4e9f08db95fc457567c3 (orchestrator: reviews + okc check
  of this md5 beside a same-day v2bw4 baseline).

## 10:40 UTC 10-29 — stack8b (Astra's two P2 fixes), CPU + preflight only, no box lines
- make_stack8b.py -> cand_stack8b.py f26366b8 (base stack8 0dbaf9eb):
  F1 MoE wgs_split: `if (g1 <= g0) return g0;` before `((g1 - 1) >> 4) << 4` (empty range: no negative left shift);
     same value for non-empty ranges. Portable FIX_OLD / FIX_NEW pair in the generator (same body in the c1b lineage).
     MoE extension names gain _ur_s8b_.
  F2 _np_o1_check: every case applies all reference.check_routing predicates (_np_o1_route_ok: range, duplicates,
     selected gap <= 2e-3, no mandatory local dropped (0.03 over the 9th), local route / distinct counts) to the O1 ids
     vs fp64 scores, and compares EVERY token's out / s2 with the v2bw4 path run on the O1 path's own ids / weights
     (prepare-only np_route_override / np_keep_route in _after_attention, cleared in a finally). Still 2 _after_attention
     calls per case; + an fp64 h / router product per case (was only on id mismatch).
- Preflight vs stack8: VERDICT PASS; 92 kernels identical; only the WGS MoE build (moe_main) changes: instr 23632 ->
  23638, regs 96 = 96, spill 0, war 3 -> 2, lda 64 = 64.
- Note (Astra): problems/decode_layer/tg_port/HANDOFF.md is absent (Grok's lane; nothing asked of Grok).
- Not done: localwarm, box lines (orchestrator batches the re-gate + A/B after all reviews).

## 10:50 UTC 10-29 — stack8b localwarmed + 4 #HOLD lines staged
- localwarm: 4 new MoE builds _ur_s8b_ (WGS + tiny / tiny2 / mid) built in the judge image and pushed; staged in
  stack/ext_cache. bf16_proj = rw8c_ (unchanged).
- stack_jobs.sh bbeef829 (+ key s8b). #HOLD lines at the END of the queue: opus-s8b-gate, -ab, -san, -spans (optional).

## 10:38 UTC 10-29 — stack8b box results (MEASURED): **clears the target on its own A/B -> PROMOTE f26366b8**
- 0607 gate: GATE ALL OK, guards OK, SOAK ALL OK, CHANGE SOAK ALL OK, SOAKS OK. "[o1] O1 on (_boundary1 deleted at T <= 8),
  every token checked, worst rel 5.1e-03, top-8 set vs fp64 changed on 2/114 tokens (all within the reference routing
  rules)". moe vs Marlin tiny 7.25e-03 (stack8 7.37e-03, v2bw4 7.14e-03), disabled []. Prepare 12.1 s first (cold)
  run (o1 check phase 0.1 s); cached in 0608: stack8b 9.7 / 9.7 / 9.7 s vs v2bw4's A/A copy 9.5 / 9.5 s.
- 0608 A/B vs v2bw4 (board): **REAL WIN paired 0.9884 [0.9875, 0.9892]** (gain 1.16 %, CI low end 1.08 % > 1 %), A/A band
  ±0.04 %; d1f 0.9423, d1s 0.9425, v1f 0.9821, v1s 0.9837; no Holm-significant loss (raw-only d16 1.0032 / 1.0046).
- 0609 san (T 1/2/3/5/8/12/16, all PASS rr=True): synccheck 0 errors sk2_kernel + moe_fused; memcheck 0 device errors
  (only the pre-existing Triton cuFuncSetAttribute host error); census _boundary1 only at grid 12 / 16, fused 544-thread
  sk2 x7, moe_fused x7, no _route_split.
- 0610 spans (v2bw4 / o1c / stack8b / v2bw4): weighted o1c +0.88 %, stack8b +1.20 %; d1s 79.6 / 77.6 / 75.2, d1f 85.3 / 82.8
  / 80.8, v1s 102.9 / 100.5 / 101.0; all OUTPUT CHECK OK.
- Open P3s (KernelLab, optional, later build): O1 wts vs fp64 judge weights in _np_o1_check; s2 minus the carried stream.
  wgs_split guard -> fold into the c1b MoE lineage at its next build (no MoE submit for it).

## 11:05 UTC 10-29 — stack8b SUBMIT FAILED (29d5090c35d64521); repro 0612 (MEASURED); stack8d prepared
- Judge prepare: "[o1] check T=1 ls=0 sc=0.02: rel out 5.41e-03, s2 5.18e-03: O1 off" (the okc check run had O1 on, worst
  5.1e-03: the 5e-3 s2 tolerance sat on the natural difference). Timing ran the never-gated O1-OFF path (_boundary1, the
  8-token fused instance with RR + rw8's routing-warp router epilogue; the 8-token instance runs rw8 ONLY with O1 off) and
  the recheck failed at verify 1 full rep 17: "6 of this GPU's experts touched where the reference touches 10".
- Source reading: rw8's O1-off ordering is a faithful transplant of v2bw4's consumer finalization (barrier 5 arrive/sync,
  quarter store -> routing-only barrier -> release RMW -> acquire fence -> quarter sum -> logits -> barrier -> acq_rel RMW
  -> top CTA); no dependency on barrier 4. No bug found by reading. MoE at T=8 = tiny2 (SASS unchanged since v2bw4).
- 0612 repro (judge-like: K=8 fresh inputs, cold L2, check_routing + outputs on EVERY replay, 3000 reps x d1 s/f + v1 s/f):
  v1 (stack8b, O1 forced off = the judge path): 0 routing / 0 output fails in 12000 calls; v2 (O1 off, rw8 only with O1):
  0 / 0. v1 gate_vj GATE ALL OK; v1 synccheck sk2_kernel 0 errors. racecheck: unusable on the sk2 TMA / mbarrier ring
  (floods hazards in the unchanged qkv8 instance, then CUDA_ERROR_ILLEGAL_ADDRESS under instrumentation).
  -> NOT reproduced (< 1e-4 per call on our box, synced replays).
- stack8d (make_stack8d.py 04502054 -> cand_stack8d.py 3f6bb41c): D1 rw8 only with O1 on (O1 off = v2bw4's finalization;
  the 8-token instance loses the rw8 code: preflight WARN = MEMBAR 18 -> 12 back to v2bw4's count, 90 kernels identical,
  no spill, war 0); D2 judge-derived O1 tolerances (out < 2.0e-2 vs the judge's >= 0.070; update s2 - a2 s1 < 2.5e-2 vs
  >= 0.11; weights vs fp64 < 2e-3); D3 a [path] line in prepare's log.

## 11:30 UTC 10-29 — KernelLab 29zb additions done; lever 1 NO-GO
- Pre-check 3 (CPU emulation /tmp/o1sim/wcheck.py, prepare's hi / lo router split, the check's formula): correct weights
  differ by <= 8.45e-05 (threshold 2e-3); deliberate wrong scalings (biased scores / no 1/sqrt(32)) show 1.9-2.1e-02.
  (The full decode prepare cannot run on sm_120.)
- s8d_jobs.sh 09a3a6d5: on / def guards also need the check's own "[o1] O1 on (" line. + line opus-s8d-off-b2bv1f
  (O1 OFF, verify 1 full, 3000 back-to-back reps). 10 #HOLD lines.
- 0615 b2fold probe: lever 1 NO-GO (NEXT_LEVERS.md: T8 tail 8.9-14.5 us hot, T1 3.7 us).

## 11:45 UTC 10-29 — 0616-0625 triage; stack8d v2 staged (#HOLD)
- 0616 on-gate GATE ALL OK + SOAKS OK, but the check's own line FAILED: "[o1] check T=1 ls=96 sc=30.0: rel out 0.00e+00,
  update 6.46e-01, weights 2.9e-05: O1 off" -> 0617-0619 skipped (KernelLab's guard worked). Cause (orchestrator + Kimi F1,
  verified): carried = a2 s1 (mine) instead of the judge's a1 a2 stream (reference.py:653): with no local route the MoE
  output is 0, so my update denominator was rounding only. Fixed to the judge's formula exactly.
- Harness bug: judge_soak's torch.sum(flush, out=sink) (no dim) crashed 0621 / 0622 after prepare; s8d_jobs.sh only
  echoed rc. Fixed: the judge's flush = a READ of a 256 MB buffer (torch.sum(flush, dim=0, out=sink), as ab_block.py; no
  host sync); s8d_jobs.sh exits 1 on any non-zero rc / Traceback / missing OK marker; new "smoke" mode (2 b2b reps).
  Local smoke (dummy torch candidate, 5070 Ti): sync all4, b2b v1f, b2b all4, and the output-fallback branch all run.
- Valid from batch 1: 0620 off-gate (GATE ALL OK + SOAKS OK, [path] O1 OFF), 0623 off-san (7/7 PASS-with-RR, 0 errors).
- Emulation (/tmp/o1sim/emu3.py, reference back half, every (T, ls, sc), same ids): check a1 / b1 / a2 = reference
  residual_coefficients to 1e-7; worst e1 3.2e-03, e2 (judge carried) 2.8e-03, ew 1.5e-04 (thresholds 2e-2 / 2.5e-2 /
  2e-3). Cases with 0 local routes give e1 = e2 = 0 there (both paths' MoE outputs are 0; hidden bitwise equal in bf16);
  the old a2 s1 denominator is pure rounding in exactly those cases (the 0616 mechanism; not reproduced numerically here:
  the synthetic draws on the 5070 Ti differ from the H200's and my per-path s1 came out bitwise equal).
- Kimi F2 folded: _np_o1_static = the prepare-time predicate shared by _np_o1_use and the [path] line; the line names
  the FA3 fallback; every call records state["np_last_path"]; judge_soak prints the captured path per shape.
- md5s: cand_stack8d.py 1c738817 (device code IDENTICAL to 3f6bb41c, 94 kernels; 33-line Python diff), make_stack8d.py
  56454abe, repro/s8d_o1on.py ad085631, repro/s8d_o1off.py fbfa60ce, repro/make_force.py cc44996d, repro/judge_soak.py
  cec747ec, s8d_jobs.sh b8d1bf46. 10 #HOLD lines opus-s8d2-* (smoke first).
- stack8e (make_stack8c.py s8d -> cand_stack8e.py 4dc9af7b, on the new stack8d): preflight PASS (58 identical, no spill,
  war 0). Its #HOLD lines (gate per O1 state + A/B vs stack8d with an A/A copy of stack8d) follow after localwarm.

## 12:00 UTC 10-29 — stack8e staged (#HOLD, not released)
- stack8e = stack8d (1c738817) + lever 6 (o-epilogue stream-only O1 work before the PDL wait, o8h instance only) + lever 7
  (packed 8-row O1 layout at T <= 4: x2 2T rows, the 8-token fused instance, a-part offset o1aoff) + Kimi F3 (the FA3
  fallback copies np_last_path back): make_stack8c.py 17a17997 `s8d` -> cand_stack8e.py 1acd1667. Preflight vs stack8d
  PASS (58 kernels identical, no spill, war 0; the F3 change is Python only).
- A/A copy of stack8d: make_aa_s8d.py e886f03f -> v_aa_s8d.py 173c69a0 (all ext names aas8d_).
- Force copies (make_force.py 4e02c3b2 `s8e`): s8e_o1on.py d7d4687a, s8e_o1off.py 9f444371 (the s8d copies regenerate
  byte-identical: ad085631 / fbfa60ce).
- localwarm: rw8f_ (stack8e bf16_proj) + 6 aas8d_ builds pushed; staged in stack/ext_cache.
- s8e_jobs.sh a2110f3f: s8d_jobs.sh + candidate md5 stamped into gate.log and required by the guard (KernelLab), FAIL on
  ^FAIL lines / < 7 PASS-with-RR in san (Kimi F4), on BAD lines / a crashed or BLOCK-DONE-less ab block (Kimi F5).
- 10 #HOLD lines opus-s8e-*: smoke, on gate / judge 1000 / b2bv1f 3000 / san, off gate / judge / san, def gate / ab (vs stack8d).

## 12:10 UTC 10-29 — FINAL STATE (box work STOPPED by Yannic: "no box access until new genuine leads"; HOLD_START re-armed)
### stack8d v2 — PARKED (cand_stack8d.py 1c738817; device code identical to 3f6bb41c)
- Files: make_stack8d.py 56454abe; repro/s8d_o1on.py ad085631; repro/s8d_o1off.py fbfa60ce; repro/make_force.py
  4e02c3b2 (regenerates the s8d copies byte-identically; base-aware since 11:55, `s8e` writes new names);
  repro/judge_soak.py cec747ec; s8d_jobs.sh b8d1bf46. Reviews of 1c738817: Grok CLEAN, DeepSeek CLEAN, Kimi F1/F2 fixed,
  F3 diagnostic only (fixed in stack8e), F4/F5 harness (fixed in s8e_jobs.sh).
- Jobs (all rc 0, MEASURED; box logs under h200/results/s8d_{on,off,def}_gate/):
  - 0626 smoke: JUDGE SOAK b2b ALL OK (cold cache after the box restart: prepare 260 s, so the deadline-gated RR / O1
    checks were skipped and it ran O1 OFF, RR OFF; a valid harness smoke).
  - ON (O1 forced on; the check's own line passed too: "[o1] O1 on ..., worst rel 5.1e-03 (out < 2.0e-2, update <
    2.5e-2), weights 1.0e-04 (< 2e-3), top-8 set vs fp64 changed on 2/114 tokens"):
    0627 gate GATE ALL OK + SOAKS OK, [path] O1 ON at T 1..8; 0628 judge 1000 x 4 shapes sync + b2b: 0 routing / 0 output
    fails, path [O1 + rw8 epilogue]; 0629 b2b v1 full 3000 reps: 0 / 0; 0630 synccheck sk2_kernel + moe_fused: 7 PASS-with-RR
    and 0 FAIL each, ERROR SUMMARY 0 errors each.
  - OFF (O1 forced off = v2bw4's consumer epilogue): 0631 gate GATE ALL OK + SOAKS OK, [path] O1 OFF; 0632 judge 1000 x 4
    sync + b2b: 0 / 0, path [RR, consumer epilogue]; 0633 b2b v1 full 3000 reps (the board-failure path): 0 / 0; san = 0623
    (same device code; preserved in h200/results/s8d_off_gate/keep_3f6bb41c_0623/).
  - DEF: 0634 gate GATE ALL OK + SOAKS OK, [path] O1 ON at T 1..8 (the default file's own check passes).
  - 0635 def A/B vs v2bw4: KILLED by the 11:45 preemption; no verdict. NOT requeued (orchestrator).
- LEFT: 0635 = `bash problems/decode_layer/stack/s8d_jobs.sh ab def`, rerun as is (must clear 1 % at the CI low end vs
  v2bw4); then the okc check of 1c738817 under the rule (beat the mean of v2bw4's judge draws).
### stack8e — local prep done, NOT staged (no #HOLD lines; the staged ones were removed at 12:10)
- cand_stack8e.py 1acd1667 (make_stack8c.py 17a17997 `s8d`): stack8d + lever 6 (o-epilogue stream-only O1 work before
  the PDL wait) + lever 7 (packed 8-row O1 layout at T <= 4) + Kimi F3. Preflight vs stack8d PASS (58 kernels identical,
  no spill, war 0). Force copies repro/s8e_o1on.py d7d4687a / s8e_o1off.py 9f444371. A/A copy of stack8d: v_aa_s8d.py
  173c69a0 (make_aa_s8d.py e886f03f). s8e_jobs.sh a2110f3f (md5 stamp in gate.log, FAIL on ^FAIL / < 7 PASS-with-RR / BAD /
  failed block). localwarm: rw8f_ + 6 aas8d_ builds pushed to the box cache; staged in stack/ext_cache.
- LEFT: stack8e two-state gate (smoke; on gate / judge / b2bv1f / san; off gate / judge / san; def gate) + A/B vs stack8d
  with the v_aa_s8d A/A, via s8e_jobs.sh (lines as in the removed block).
### Closed this round
- Lever 1 (_boundary2 fold): NO-GO (0615, T8 tail 8.9-14.5 us). Lever 4 (T=32 fused pooler + router) and the MoE final fast
  path port: CLOSED by the orchestrator / KernelLab (KB D-T32-ROUTE-DESK, D-FFPI-PORT). No further micro levers queued.

## 2026-10-29 18:23Z: DECODE group staged as #HOLD for the long window (queue end, 12 lines)
- D1 `opus-s8d2-def-ab` reruns 0635 (stack8d def vs v2bw4).
- D3 `opus-s8d-ncu`: ncu_proj/run_ncu.sh (README there).
- D2 stack8e, three sub-chains:
  - smoke -> +on gate/judge/b2bv1f/san;
  - off gate -> +judge/+san;
  - def gate -> +A/B vs stack8d.
- Preflight of stack8e re-run: PASS. All builds warm.
- Lever 5: desk estimate +0.11 % central (< 0.2 %), not built (NEXT_LEVERS.md).
- 18:34Z rev (KernelLab 29zo):
  - +`opus-s8d-nsys` (ncu_proj/run_nsys.sh: L2 gap rule at T128/256 plus sk2 durations at T1/8/16).
  - ncu now runs with --cache-control none plus a cold reference, and a > 15 % nsys cross-check.
  - L1 (K7/K8 stamps) was SKIPPED: estimated 2-3 h of prep. The K7 tail is identical to v2bw4's. The K8 PDL block differs only by 4 new __shared__ declarations, so stamp stack8d.
  - Existing hooks a future build can reuse: moe OKC_DEBUG + scratch[3] dbg (8 slots per CTA); sk2 SK2_DIAG dg&32 (per CTA smid / start / end at dbg[8192+3cta]).
- 19:21Z: batch results analyzed (ncu_proj/ANALYSIS.md; KB D-NCU-PROJ, D-L2-FOLD-NSYS).
  - stack8d def A/B 0645 REAL WIN 0.9876, okc 2.1373, submitted 5b8607ef (orchestrator).
  - stack8e 0650 NOISE: parked, its soak lines dropped.
  - Prologue fold CLOSED. Lever 5 revised to +0.28 % realistic, pending a per-CTA stamp step.
  - ncu's cycles / duration read 1.75-1.80 GHz. The cause is UNRESOLVED; the 10-27 logs show the lock working with an idle 1830 read. Probes now read the clock under load.

## 2026-10-29 19:45Z: STAMP PROBE staged (#HOLD, queue end: opus-stamp-clock -> +opus-stamp-run), lab copy only
- Files (problems/decode_layer/stack/stamp/, README there):
  - cand_s8d_stamp.py d1488c3f (make_stamp.py c78e423f from cand_stack8d.py 1c738817);
  - stamp_drv.py 228b82de, stamp_sum.py 470751e7, stamp_jobs.sh 7f724b70, MD5SUMS 007486ba.
- Builds: stm2_ bfp (-DSK2_STAMP=1) + 2 MoE tiny okc_debug1. Warm locally; staged in stamp/ext_cache.
- Preflight vs stack8d: WARN (qkv regs 71 -> 75, theoretical CTAs/SM 3 -> 2; harmless at 96 CTAs; 0 new spills).
  - The first version used SK2_DIAG=1, which spilled the fused instance and dropped CTAs/SM. Replaced by SK2_STAMP.
- Pre-registered: LEVER_A_DECISION GO if routing CTA last >= 80 % and D >= 1.5 us at T8 and T16 -> build stack9 (stack8d + lever A).
  - Also L1_R1 / R2 (across replays) / R3 as in 29zd. The clock is checked UNDER load (nvidia-smi during a warm loop + spin); exit 4 below 1950 MHz.
- ncu_proj/ANALYSIS.md §0 reworded: the clock cause is UNRESOLVED (orchestrator: the 10-27 logs show the lock working with an idle 1830 read).

## 2026-10-29 20:08Z: stamp probe rev 2 for the NEXT window (desk / local; KernelLab review pending)
- Unchanged: make_stamp.py c78e423f, cand_s8d_stamp.py d1488c3f (device code and builds as reviewed).
- New md5s:
  - stamp_drv.py 228b82de -> **181a38d2**: the fixed 1950 MHz floor is replaced by a stability rule.
    - Rule (loaded nvidia-smi, 0.5 s settle dropped): n >= 5, median >= 1800, min >= median - 15, no power / thermal bits (0xEC), spin within 2 % of nvidia-smi.
    - End of run: also within 15 MHz of the start. The clock is recorded in clock.json and in every npz.
  - stamp_sum.py 470751e7 -> **3eb1fb1b**: prints every us margin raw plus "eq1980" (raw x clock / 1980). Decisions are on RAW us (pre-registered).
  - stamp_jobs.sh 7f724b70 -> **d851f471**: comments / exit-4 meaning only.
  - MD5SUMS 007486ba -> **d0b384ad**.
- Units decision (before any data): GO / NO-GO (>= 1.5 / < 0.8 us) is judged on RAW box us, because:
  - thresholds, prior and %-per-us all come from ~1830 MHz box data;
  - the judge clock is unmeasured;
  - the routing tail is partly memory latency.
- Tonight's 0657 / 0658 were flushed at 20:06:48Z with the REVIEWED files; my edits landed 20:07:16Z.
  - Expected outcome: exit 4 at 1830.
  - If the rsync caught the edit halfway, the job's md5 check exits 1 instead. No stamp data either way.
- Next window: requeue opus-stamp-clock -> +opus-stamp-run unchanged except the md5s above (the sync field re-pushes the stamp folder).

## 2026-10-29 20:57Z: stamp run 0662 judged (desk). Lever A = PROVISIONAL GO (formally GRAY: a validity check failed at T8)
(a) T2 / T4 "3 sk2 launches": WRONG EXPECTATION in my driver, not a capture problem (MEASURED + SOURCE).
  - Slot check (stamps_T*.npz): T1 / T8 / T16 fill qkv 96 / o 256 / pr 128 (exactly 1 routing CTA) / un 128 or 256 CTAs.
  - T2 / T4 fill qkv / o / pr; the un slot is empty.
  - Cause: NP_MM_PICK (2, "un") and (4, "un") are False, so the unpooler at T 2..4 runs cuBLAS / Triton split-K, not sk2 (dense()).
  - KernelLab's hunch ("the O1 path launches differently") does not hold: T8 runs O1 too and launches all 4.
  - Lever A data at T2 / T4 is valid: slot 2 = the fused pr, 1 routing CTA, 32 tile finalizers.
(b) T8 stamped vs unstamped rel 4.0e-3 (2-replay g0 noise 0; reference OK): NOT a stamp-caused path change (SOURCE), probably timing-dependent numerics (CLAIMED, unproven).
  - g0 and g1 run the SAME binary. The only runtime difference is dbg != nullptr (sk2) and p.dbg != nullptr (MoE).
  - Audit: every dbg / p.dbg use in sk2 and the MoE tiny2 build is a store behind SK2_STAMP / OKC_DEBUG, or dead code (dgv = 0, WGSFIT / UR off at T8). No read and no branch changes the computation.
  - A 4e-3 jump looks like a discrete near-tie flip (e.g. one top-8 expert; prepare's own check reports 2/114 tokens changed vs fp64, within the rules).
  - Timing-dependent float order does exist in the pipeline: the MoE's ss atomicAdd, and T16's g0-vs-g0 noise of 2.3e-5.
  - The 2-replay noise estimate is too weak to rule out the same at T8.
  - Either way, the routing work is data-independent: fixed 8 selection rounds over 256 keys per token. So the T8 TIMING (D) is valid for lever A even if a token's ids flipped.
  - My own pre-registered validity rule still failed, so T8 is formally unvalidated.
(c) Under the pre-registered rule: T16 alone passes (D 3.07 us, last 100 %), but the rule needs T8 AND T16 -> GRAY. With T8's timing accepted: GO (T8 D 3.84).
  - Verdict: PROVISIONAL GO, as KernelLab (zze) put it. Build stack9 as a lab build, not a standalone window; it rides along with the next justified window as an A/B plus a fixed re-stamp.
(d) Margins (raw, 1815-1830 MHz). S = margin over the next-latest CTA. Routing work = routing CTA verdict -> last routing-warp end.

| T | D (us) | S (us) | routing work (us) |
|---|---|---|---|
| 1 | 2.30 | 0.78 | 2.14 |
| 2 | 2.30 | 0.82 | 2.05 |
| 4 | 2.30 | 0.77 | 2.11 |
| 8 | 3.84 | 2.19 | 3.62 |
| 16 | 3.07 | 0.74 | 10.56 |

  - The single-token routing costs ~2.1 us. Its compute is ~0.3 us (8 x warp-reduce rounds), so most of it is latency, probably the cold router-bias __ldg plus the __ldcg logits round trip after the counter (DERIVED from source, unmeasured).
  - So the per-token cost matters at T1 too, not only the token spread.
  - Refined estimate (pre-registered formula, T8 + T16): best +0.44 %, realistic +0.24 %.
  - Adding T1's S (post-hoc, CLAIMED): best ~+0.61 %.
(e) stack9 plan (lab build; no box request):
  - A1 (first, intra-CTA, no new cross-CTA sync; small):
    1. Router bias into smem at fused-kernel entry before griddepcontrol.wait, in every fused CTA (a weight: 1 KB); np_rr_route_warp reads smem.
    2. After the routing verdict, the 4 routing warps load ALL T tokens' logits into smem in one parallel L2 round trip (today: per-warp, token by token).
    3. Unchanged: selection keys / rounds / ties, so the numerics are bit-identical to stack8d by construction.
    - ESTIMATE: removes 0.5..1.0 us of routing latency at every T, capped by S -> +0.1..+0.3 % decode.
  - A2 (only if A1's re-stamp still shows T8 routing work > S + 1 us): cross-CTA spread (CTAs c < T poll the second-level counter, 1 token each).
    - R2 measured an in-kernel flag handoff at ~0.5-0.8 us, which eats much of the gain at T1 / T16. So A2 targets T8 mainly.
  - Gates (both O1 states; the routing code is shared by the O1-on rw8 path and the T 9..16 consumer path):
    - preflight vs stack8d (0 new spills; fused-instance regs <= 96);
    - a host test of the selection on recorded logits (ids / wts bit-identical to stack8d's warp routine);
    - smoke; def gate; A/B vs stack8d (A/A v_aa_s8d, 6 blocks). Promotion rule unchanged.
    - Soaks / san (on + off) only after an A/B win.
  - Fixed re-stamp (ride-along, ~5 box min):
    - the expected sk2 count per T from NP_MM_PICK;
    - g0 noise over 10 interleaved replays, with id flips counted separately; FAIL only on the reference check or a launch-count mismatch;
    - sub-stamps inside the routing (after bias load, after logits load, end) to split the 2.1 us;
    - run on both stamp copies (stack8d and stack9).
  - Ride-along box total ESTIMATE: re-stamp 5 + smoke / def gate / A/B ~35 = ~40 min; + ~30 for soaks only if the A/B wins.

## 2026-10-29 21:03Z: stack9 first step NOT built: the approved design (smem bias + parallel logits) is ~0 by measurement (KB D-RR-SELECT-BENCH)
- Local bench of np_rr_route_warp (sm_120): ~3,800 cycles per token, which matches the box's 2.1 us at T1.
  - Breakdown: loads 800, sigmoid 1,100 (8 serialized division slow-path blocks), rounds 1,500, stores 260.
  - The loads are already overlapped / prefetched, so smem bias + one logits round trip saves ~0.
- Best bit-identical variant: V3 (branch-free exact reciprocal + tree max), -11..13 %, i.e. ~-0.25 us per token at 1830 MHz.
  - ESTIMATE: +0.05..+0.15 % decode (T1 0.05, T8 0.08, T16 capped by S).
  - That is below what a 6-block A/B resolves, and a micro-opt by Yannic's rule.
- Lever A's remaining value is the cross-CTA token spread (A2).
  - A2 + V3 ESTIMATE: +0.2..+0.3 % realistic, ~+0.45 % best.
  - It needs a counter poll in the routing warps of CTAs c < T (R2: in-kernel handoff 0.5-0.8 us), and two-state gates. ~3-4 h build.
- Decision needed from the orchestrator / Yannic:
  - (1) build A2 + V3 as stack9 (A/B can resolve ~+0.3 %);
  - (2) park lever A (top 50 needs ~+1.3 %; lever A tops out near +0.45 %);
  - (3) build V3 only (not recommended: unresolvable).
- Nothing staged. Files: stack9/rr_bench.cu 1f5a9f39, rr_seg.cu ff7b009f, rr_variants.cu 0ab0104f.

## 2026-10-29 21:21Z: STACK9 BUILT (A2 + V3) + fixed re-stamp, staged #HOLD (queue lines 326-341); see stack9/README.md
- md5:
  - stack9/cand_stack9.py 79af7d41 (make_stack9.py 1dac8e1e), repro/s9_o1on.py 950fa6bf / s9_o1off.py b3074176 (make_force.py ab3686b7, key s9; s8d / s8e copies unchanged);
  - bitid.py bafa66bc, s9_jobs.sh a08dc69f, rr_variants.cu 0ab0104f, stack9/MD5SUMS 30a7e24d;
  - stamp/cand_s9_stamp.py ca8070f6 (make_stamp.py 84475f7e, arg s9; cand_s8d_stamp.py unchanged d1488c3f), stamp_drv.py 6276b4f6, stamp_sum.py 55e939b5, stamp_jobs.sh b475cf04, stamp/MD5SUMS e676a884.
- Checks:
  - preflight PASS (0 flags, regs <= 92, 0 spills, war 0);
  - V3 bit-identity: bench 0 mismatches + exhaustive reciprocal + sm_90a SASS sequence identical to the compiler's fast path;
  - stack9 stamp copy preflight vs stack9: the same 2 harmless qkv flags as the stack8d copy.
- Lines:
  - R: opus-s9-clock -> +opus-s9-restamp (~8 box min);
  - S: opus-s9-smoke -> +bitid -> +def-gate -> +def-ab (~37 box min);
  - W (only on an A/B win): on gate / judge / b2bv1f / san + off gate / judge / san (~30 min).
- Pre-registered: decode +0.29 % best / +0.16 % realistic. Re-stamp KEEP / GRAY / KILL on a >= 1.0 us tail reduction at T8 / T16 (expected ~0.95 / ~7.9 us).
- Fixed re-stamp:
  - launch count from the candidate's picks (T2 / T4: 3);
  - 5 interleaved g0 / g1 replays with noise and id flips reported, not failing; FAIL only on the reference check or a launch-count mismatch;
  - routing set = top CTA + A2 waiters.
  - Routing sub-stamps were dropped: the local bench already split the 2.1 us.
- 2026-10-29 (after KernelLab zzg, A2's wait reviewed SAFE): stack9/README.md reworded on deadlock freedom; README md5 3f625a1c.
  - The new wording does not rely on co-residency: only CTAs 1..T-1 spin; the finalizers never wait; the MoE cannot take SMs before every CTA has run launch_dependents or exited.
  - No code change. make_stack9.py's docstring keeps the old sentence, so the reviewed md5s and MD5SUMS are unchanged.
  - Run order (orchestrator): ONLY chain R (opus-s9-clock -> +opus-s9-restamp) goes into the combined window.
  - S and W stay #HOLD and run only on A2_DECISION KEEP, in a later window. GRAY or KILL parks A2.

## 2026-10-30 08:48Z: re-stamp 0667 judged (desk)
1. Under the pre-registered same-run rule: **INVALID** (no A2_DECISION).
   - The stack8d half ran on the cold first prepare (267 s), and stack8d's prepare deadlines fell back to O1 OFF / RR OFF ([path] line).
   - So slot 2 had no routing CTA, and STAMP_CMP had no stack8d data. Not GRAY and not KILL.
   - stack9's own "LEVER_A GRAY" uses the old single-routing-CTA rule, which does not apply to stack9.
   - Side finding (MEASURED): a cold first decode prepare makes stack8d silently drop to O1 OFF / RR OFF on the lab box. Every window needs a decode warm-up line before timing or stamping.
2. Cross-night (0662 stack8d vs 0667 stack9; both 1830 MHz, same stamp method; NOT a same-run comparison, confounded).
   - Routing tail D = latest routing-CTA end - median CTA end:

| T | stack8d D (us) | stack9 D (us) | reduction (us) |
|---|---|---|---|
| 1 | 2.30 | 1.28 | -1.02 |
| 2 | 2.30 | 1.41 | -0.89 |
| 4 | 2.30 | 1.28 | -1.02 |
| 8 | 3.84 | 1.54 | -2.30 |
| 16 | 3.07 | 1.79 | -1.28 |

   - Both T8 and T16 clear the 1.0 us KEEP line about 2x; the pre-registered expectation was ~0.95 / ~7.9.
   - Routing-set "last" share fell to 47-77 % (7 % at T16), and the margin over the next-latest CTA (S) fell to 0 / 0.26 / 0 us at T1 / T8 / T16.
     - So the routing tail is no longer the fused kernel's end; a further routing lever is worth ~0 (+0.02 %).
   - Routing work: T1 2.14 -> 1.76 us (V3 alone, -18 %); T8 3.62 -> 1.66 us.
   - Estimated stack9 gain over stack8d (DERIVED; kernel-end reduction = min(routing reduction, S_old) - S_new):
     - T1 min(0.38 routing-work cut, 0.78) = 0.38; T8 2.19 - 0.26 = 1.93; T16 0.74 - 0 = 0.74 us.
     - Decode: 0.38 x 0.217 + 1.93 x 0.164 + 0.74 x 0.108 = **+0.48 % best, ~+0.26 % realistic** (x 0.55). Pre-registered was +0.29 / +0.16.
   - Caveat: the unstamped graph times (stamp_drv g0), 0662 -> 0667, are T1 +0.80, T8 -0.80, T16 +0.24 us (cross-night, noise around +-1 us).
     - They neither confirm nor refute the gain. Only a same-run A/B does.
3. Recommendation for the next window:
   - Warm-up first: `bash problems/decode_layer/stack/s8d_jobs.sh smoke def`.
   - Then run S (smoke -> bitid -> def gate -> A/B vs stack8d). The A/B answers the only question that matters (decode time). With 0645's CI width (+-0.06 %), a +0.26 % effect is resolvable.
   - Optional (+~5 min): rerun the re-stamp (both halves, same run, warm) to close the falsifier formally. It is diagnostic and does not gate S.
   - Under the orchestrator's rule S needs KEEP. INVALID + cross-night KEEP-level tails = my call: provisional KEEP.
4. V1z (skinny-only MoE smem budget, -0.85 us at bs8): yes, stack it.
   - It touches the MoE (K7); stack9 touches the fused pooler + router (K6) tail. Different kernels, expected additive: T8 ~0.85 x 0.164 = +0.14 % if the decode MoE behaves like the standalone one.
   - Possible interaction (CLAIMED): if V1z's smaller smem lets MoE CTAs co-reside with the last fused CTAs, the MoE prologue overlaps stack9's waiters. That would help, not hurt.
   - Plan: port V1z onto the stack9 base as stack10, with its own bitid (the MoE path); add it as a second arm next to stack9 in the same window's A/B vs stack8d (the A/A stays v_aa_s8d).
- 08:50Z: chain S restaged (PROVISIONAL KEEP, orchestrator).
  - First line: `opus-s9-warm` (stack9/warm_restamp.sh 1fe625b3) = the stack8d smoke as decode warm-up, then stamp_jobs.sh restamp (both halves, same warm run).
    - The line's rc is the warm-up's; a re-stamp failure prints "RESTAMP FAILED (diagnostic only)" and does not gate S.
  - Then: +opus-s9-smoke -> +bitid -> +def-gate -> +def-ab (queue lines 331-335). W stays held.
  - ESTIMATE ~13 + ~37 = ~50 box min.
- stack10 (stack9 + V1z): WAITING for the Rethinking session's transfer check and exact edit (file:line, smem bytes per build), forwarded by the orchestrator. Nothing built yet.

## 2026-10-30 09:13Z: STACK10 BUILT (stack9 + V1z) and staged #HOLD (queue lines 337-340 + W10 350-356); see stack10/README.md
- md5:
  - stack10/cand_stack10.py 1c7a451e (make_stack10.py ed01a099; V1z edits pinned 85073cb4 / c01f94ae / f8f6636b);
  - repro/s10_o1on.py eae0543f / s10_o1off.py 73719bd9 (make_force.py af066040, key s10; earlier copies unchanged);
  - bitid10.py 5ce65789, s10_jobs.sh 5df13cef, stack10/MD5SUMS f295a5be.
- Preflight vs stack9 PASS, device code identical.
- BUG FIXED: the V1z edit as forwarded fails to import in decode. The MID module name is 202 characters, beyond CPython's 200-character PyInit lookup. Names over 190 characters now get a hashed tail.
- Lines:
  - opus-s9-warm now also syncs stack10.
  - Chain: warm -> S (s9 smoke / bitid / def-gate / def-ab) -> +s10 smoke -> +bitid (+HIST) -> +def-gate -> +def-ab (3 arms: A/A, vs stack8d, vs stack9 direct).
  - W10 is held until a win.
- Box min ESTIMATE: warm + re-stamp ~13, S ~37, stack10 ~49 (smoke 2, bitid 4, gate 6, A/B 3 arms ~37) = ~99 min. W / W10 (+~30 each) only on wins.
