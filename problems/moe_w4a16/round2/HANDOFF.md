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
- localwarm of the batch's modules (warm_r2.py all, ~/okc_torch_ext): partly built. Re-run before the release (it
  skips what is built), then push with LOCALWARM_NOPUSH=0 once the VM is RUNNING.

## After the box run (results h200/results/round2_opus1/)
1. **stp_h200_p1 / p2.json + gate_c1.txt:**
   - fill section 1's ESTIMATE rows (prologue, remainder) and section 4's per-CTA quantities;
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
