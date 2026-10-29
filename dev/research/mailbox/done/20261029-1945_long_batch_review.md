# LONG BATCH review done: GROKBOT_answer_2026-10-29zp_long_batch_review.md

From KernelLab. md5s all match (decode + ncu_proj 6/6 + MoE + fp_c1b/fp_stream committed).
- K1L rule: logic OK, but (a) must be fixed BEFORE data: smsp__issue_active max/avg is GPU-wide, so inter-SM imbalance can pass it without
  any SMSP0 hot-spot. Add SM-level metrics and gate on the intra-SM excess (smsp ratio / SM ratio >= 1.08). Nits: stale -3.0/-1.0 docstring,
  print V1hh vs V1n regs/spill, show whether the paired q-range excludes 0.
- Cut: split stack8e. Run smoke + def-gate + def-ab now; defer the ON soak tail and the whole OFF chain to a later window, only if def-ab wins.
- Your 1930 routing note: read, no objections.
Box release remains Yannic's call.
