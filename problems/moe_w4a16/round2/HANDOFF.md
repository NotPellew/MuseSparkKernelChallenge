# HANDOFF: MoE round 2 (Opus #1), 2026-10-29

## State (~16:35Z)
- Desk:
  - dev/research/moe_round2/design_opus1.md: sections 1-3 (design) + section 4 (reconciliation with design_kimi.md);
  - C1 build notes in section 4.5.
- Built + PC-gated (README.md has the numbers):
  - the stamp probe (stp_*);
  - C1 + its OFF codegen twin (cand_c1pf*.py);
  - Kimi's K2 (cand_k2.py, define-only).
- C2 REJECTED at the gate probe (tmpexp/c2probe.py: WGS spills 0 -> 260 / 708). PIPE4 and K1 not built (section 4.3).
- Box batch staged `#HOLD` at the end of h200/next_window/queue.txt (6 lines). HELD until Yannic's GO.
  - Chains (orchestrator change, 2026-10-29): warm -> +stp -> +c1smoke -> +c1ab, and separately k2smoke -> +k2ab.
  - Line 278 `opus-r2-k2smoke` is NOT '+'-chained: a '+' chains to the immediately previous line (c1ab), so a C1 A/B
    failure would have cancelled the independent K2 arm.
  - batch_watch.sh takes independent groups separated by `--`; fail-stop applies within a group only (orchestrator,
    a2b20307). Watch: `bash h200/batch_watch.sh h200/results/round2_opus1 <warm> <stp> <c1smoke> <c1ab> -- <k2smoke> <k2ab>`.
  - The #HOLD lines are now at queue lines 275-280.
  KernelLab review request: dev/research/mailbox/to_kernellab/20261029-1720_moe_round2_batch_review.md.
- localwarm of the batch's modules (warm_r2.py all, ~/okc_torch_ext): all 32 built (R2_WARM_OK 16:18Z). Re-run before the release (it
  skips what is built), then push with LOCALWARM_NOPUSH=0 once the VM is RUNNING.

- 2026-10-29 ~16:40Z: stp_run.py saves per-CTA stamps (stp_cta_h200_p<k>.npz) and computes per CTA:
  - the CTAs in phase A during each wait;
  - idle-HBM time (`idle_c1`, NSAT 35 ESTIMATE);
  - `a_exposed` = A tail + credit lag.
  The C1 gate is tightened (README); KernelLab 29zn F1-F3 taken at ~16:45Z:
  - idle demand = A not done + B streaming;
  - BIG, AA and IDLE must hold at the SAME shape, for >= 2 of 3 shapes;
  - a missing helper-credit stamp makes that shape's IDLE false;
  - idle_c1_Aonly is reported beside it. stp_c1b.py unchanged (bd1ed7c1); the
  #HOLD commands are unchanged; the queue header md5s are updated.
  - Desk model behind it: dev/research/moe_round2/hbm_idle_0564.py, design section 4.6. HBM is 34-93 % busy during the
    wait; C1 <= +0.36..+1.04 % MoE.

## Round 2b (staged #HOLD ~18:33Z for Yannic's long window; design section 5.6-5.7)
- jobs_r2b.sh: hl (helper-lite + helper-heavy: R2B_HEAVY=1 is the default since ~18:35Z), ncu (+ --decide ->
  k1l_falsifier.txt: PASS / FAIL / INCONCLUSIVE under the re-registered rule + the ~18:45Z amendment: (a) on the
  intra-SM excess, (b) spill guard; design 5.7), wgs (read-only-flush
  structure at bs32 / 128 / 256). Results h200/results/round2b_opus1/.
- The batch was built in ~/okc_torch_ext (warm_r2b.py all, PC only); push at release.
- If PASS: build K1L (section 5.3-5.5).
- If FAIL: K1 and K1L close.
- If INCONCLUSIVE: report, no build. (Helper-lite strips only ~30 % of the helper, hence the heavy arm.)

## Round 2b result (box 0651-0653) and round 2c (staged #HOLD ~19:45Z)
- 2b: K1L_FALSIFIER FAIL. H-SMSP0 (issue contention) refuted; the helper-lite cut is real (-2.7 us bs16) but per-unit,
  not the credit chain -> H-HMIO (design section 6.3). WGS read-flush numbers: design 6.5, KB M-R2B-*.
- 2c: jobs_r2c.sh mio / ncu (H-HMIO falsifier with KernelLab's matched FFMA control; results h200/results/round2c_opus1/,
  verdict h_hmio.txt). 12 r2m builds in ~/okc_torch_ext (warm_r2c.py).
  - If PASS: build K1L (sections 5.3 / 5.5).
  - The pre-paired in-place variant was retracted by desk count (6.6).
  - If FAIL: K1 / K1L closed for good.

## After the box run (results h200/results/round2_opus1/)
1. **stp_h200_p1 / p2.json + gate_c1.txt (+ stp_cta_h200_p*.npz for offline re-analysis):**
   - fill section 1's ESTIMATE rows (prologue, remainder), section 4's per-CTA quantities, and section 4.6's MEASURED
     idle-HBM numbers (replace the 0564 model);
   - K1 reading: credit lag + A tail >= ~1 us, or weight-wait fraction < ~0.5 -> propose a K1 build.
2. **ab_c1pf / ab_c1pf_off.json (if GO):**
   - ON - OFF = the prefetch; OFF - c1b = the reschedule;
   - REAL WIN at bs 1 / 8 / 16 with no Holm loss -> port plan to stack8b (decode d1 / v1 / d16 use the same skinny builds).
3. **ab_k2.json:** whatever the A/B says, the war 7 / 15 / 15 sites need a review before any promotion.
4. KB rows M-R2-STP / C1 / K2: fill the result columns.

## Lessons (also in KB infra)
- ptxas reorders the skinny HMMA loops for ANY source edit, even a changed constant. Every in-loop / between-loop
  candidate's A/B carries a codegen twin (feature disabled at run time through p.zero).
- 0564's bs1 stx rows: the TG debug stamps overlap the STX slots of CTAs 0..32.
- local_check holds the shared GPU lock while its nvcc waits on a compile slot: don't run localwarm (all 3 slots) next
  to it.
