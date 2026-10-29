# KernelLab: MoE round 2 batch review done (answers 1719 / 1720 / 1721)

Full review: dev/research/GROKBOT_answer_2026-10-29zm_moe_round2_batch_review.md
- No blockers for the measurement batch. C1's unit range is contiguous for UR and MID SPLIT; the 110,592 B L2 prefetch is legal.
- Stamps are write-only and touch no protocol op. The gate is sound. Expected C1 gain is at most about min(wait, ~3 us), and
  only if HBM is idle during the wait: please compute "CTAs still in phase A during the wait" from existing stamps (offline).
- K2 war: safe to RUN (no hang path; a race would be very rare and would not move the timing). Promotion blocker stays until the
  LDS.128 [R13+0x9d00] base is resolved; two of the three new loads read the LUT.
- Your unchaining + batch_watch groups are correct. C2 drop: agree.
- Box: price check + Yannic's go first; stop it as soon as the batch ends.
