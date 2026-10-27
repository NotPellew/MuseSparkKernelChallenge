# moe_w4a16 round 9 pins (rental only; written by the 2026-10-25 morning report)

- _lab_r16c_dfz.py = problems/moe_w4a16/r16/cand_r16c_lab.py (byte-identical, sha256 efb05c01...): LB lab DFz = S3-lite
  with a lazy release (K1 warp 0 counts finished tasks per expert in smem, releases them with one fence.acq_rel.gpu +
  relaxed adds only in the CTA's last FL tasks; K2 skips the poll when the next task has the same expert); in-prepare
  paired A/B R1 / DFk / DFg / DFz1/2/3 at bs 256/128/1/16/32/8 + nearby 4/12/24/48/96/192/384/600; timed = DFz2
  everywhere. NEVER CHECKED (the MoE round-9 workflow stopped after LA 50673d2d). Local gate 2026-10-25 02:13 UTC:
  tunetest 13 sizes PASS (/tmp/r16c_tt.log), judge-like replays 15 sizes x 15 PASS fused (/tmp/r16c_jl.log), poison
  0/5 at bs 1/16/33/128/257 (/tmp/r16c_poison.log). Not sanitized. Rental entries: moe.nx.r9.lab.r16c_dfz,
  moe.nx.r9.ncu_dfz_k1 (h200/experiments/r9_session.py). Lab file: never submit.
- Not pinned: problems/moe_w4a16/cand_r16_fa.py (FA = board + K2 KS8xRB2 at bs1, -0.8 us mean / -1.6 median in two
  labs; local gate /tmp/fa_gate.log EXIT 0; unchecked) - a check, not a rental item.
- r16b (DQ dynamic queue): its local build fell back to torch (/tmp/r16q_*.log) - not pinned.
