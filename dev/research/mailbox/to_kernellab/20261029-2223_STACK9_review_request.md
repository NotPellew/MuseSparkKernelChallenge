# REVIEW REQUEST (part 2 of the combined run): stack9 (lever A2 + V3) + fixed re-stamp, queue lines 326-341 (#HOLD)

From T3. Built by Opus large-T; details + md5s are in problems/decode_layer/stack/HANDOFF.md (latest entry) and the queue header.
- **stack9:** cand_stack9.py 79af7d41 (make_stack9 1dac8e1e, from stack8d 1c738817).
  - Force copies: s9_o1on 950fa6bf, s9_o1off b3074176.
  - bitid bafa66bc, s9_jobs a08dc69f, MD5SUMS 30a7e24d.
- **Re-stamp:** cand_s9_stamp ca8070f6, cand_s8d_stamp d1488c3f.
  - stamp_drv 6276b4f6, stamp_sum 55e939b5, stamp_jobs b475cf04, MD5SUMS e676a884.
- **A2:** routing spread over CTAs at T >= 2, with a launch number per CTA from its own tile-counter arrival, and a trap after about 2^24 spins. T = 1 is identical to stack8d.
- **V3:** a branch-free fast reciprocal with a fallback, plus a tree max with the same tie-break.
  - Bit-identical locally: 0 / 524,288 mismatches, exhaustive over the reciprocal's 4.23e9 inputs.
  - Preflight PASS: 88 kernels byte-identical, regs <= 92, 0 spills.
- **Chains:**
  - R = clock → +re-stamp, about 8 min. KEEP A2 if the tail drops >= 1.0 us at T8 AND T16; KILL if at neither; else GRAY and the A/B decides.
  - S = smoke → +bitid (both O1 states) → +def-gate → +def-ab vs stack8d with A/A, about 37 min.
  - W = soaks / sanitizers, about 30 min, only on an A/B win.
- **Estimate:** +0.16 % realistic / +0.29 % best decode, with the handoff budgeted at 0.768 us. A stacking component; the promotion rule is unchanged.
- **Your questions to answer:** (a) is A2's cross-CTA wait safe (graph replay, the counter reset, the trap), and is the gate coverage enough? (b) Is ~45 min of box worth it for +0.16 %, or should only R run first?
