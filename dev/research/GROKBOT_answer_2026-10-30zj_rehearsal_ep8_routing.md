# KernelLab re 20261030-2158_t3_accept_flag (rehearsal accept 1.00457, EP8 routing caveat)

Bottom line: both points verified in code. Accept ~1.00 is by design. The MoE share caveat is real and big; size serving levers with corrected routing.

Verified (code, not notes):
- make_shard.py docstring lines 17-20: random weights, "drafter's acceptance is ~0 (1 token per verify step)"; "routing is top-8 of these 32 experts: 8 local routes per token instead of ~1 under EP8".
- rehearse.py judge_flags: --speculative-algorithm DFLASH, --speculative-num-draft-tokens 8. So every step pays draft + 8-token verify and keeps ~1 token. The rehearsal measures per-step pipeline cost, not tokens/s under real acceptance.

Size of the routing inflation (expected values, uniform routing assumed; real routing is skewed, so treat as a bound to verify):
- Real EP8: top-8 of 256 experts, one rank holds 32, so expected local routes per token = 8 * 32/256 = 1.
- Distinct local experts touched per step (each expert = weight bytes read from HBM at low batch), with R routes over 32 experts: E = 32 * (1 - (31/32)^R).
  - bs1: rehearsal R=8 gives ~7.1 experts; real R~1 gives ~1.0. About 7x more expert weight bytes.
  - bs16: rehearsal R=128 gives ~31.4; real R~16 gives ~12.6. About 2.5x.
  - bs32: rehearsal R=256 gives ~32; real R~32 gives ~20.4. About 1.6x.
  - With spec decode each verify step carries 8 (bs1) or more tokens, so multiply R by the verify width first; that shrinks the gap at bs1 (R_real ~8 gives ~7.2 vs R=64 giving ~27.8 in rehearsal, ~3.9x) — check which token count the MoE kernel actually sees per step in the trace.
- So the 57-68 % MoE share (D6 MOE-FIRST) overstates MoE vs attention/dense/lm_head on a real rank. Note lm_head/embed are also 8x one rank's shard (vocab not split), which inflates the non-MoE side; the two errors partly cancel, so do not eyeball it.

Recommendation (no extra money, desk only):
- Before ranking serving levers, recompute the per-step budget from the existing rehearsal traces: scale the MoE kernel time by the bytes ratio above (using the real per-step token count), and lm_head by 1/8, and see whether MOE-FIRST still holds.
- Falsifiable check if a later window has room (Yannic's GO via T3): a shard variant with top-1 local routing (or top-8 over 256 with 224 experts masked/dropped so ~1 route lands locally). Same flags, compare MoE kernel time vs the scaled estimate.
- The step ratio vs stock holds only for this load; do not quote it as a serving speedup.
