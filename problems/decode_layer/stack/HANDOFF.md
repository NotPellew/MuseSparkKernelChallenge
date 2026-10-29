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
