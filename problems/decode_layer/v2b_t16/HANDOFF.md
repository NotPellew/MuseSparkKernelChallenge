# v2b_t16 HANDOFF (item A: v2bw4's T <= 16 remainder; Opus decode lane)

## 09:10 UTC 10-29 — rw built on o1c, queued (behind the o1c batch)
- make_stw4.py (lab phase stamps of the fused launch, not generated / not queued yet).
- make_rw.py o1c|o1b -> cand_rw_o1c.py 2ed8be4b / cand_rw_o1b.py 841e6382: router epilogue on the routing warps (see the
  generator docstring). Preflight vs o1c PASS (no spill, war 0; fused 89/90 and 84/90 regs), WAR analyzer 0 unprotected
  (96 protected), localwarm pushed (rwc_ / rwb_), ext_cache staged (gitignored).
- Queued at the END: opus-rw-gate / -spans / -ab (rw_jobs.sh 6d6d9312, arg o1c), opus-rw-san (rw_san.sh 01aa505c).
  KernelLab note 20261029-1010. If o1c loses to o1b: same jobs with arg o1b.
- Plan: ONE stacked decode candidate (O1 + rw + Grok's TG/FINPF switches) whose A/B vs v2bw4 clears 1 % at the CI low end.

## 09:40 UTC 10-29 — rw results (MEASURED) -> rw8 built (not queued)
- 0585 gate ALL OK + SOAKS OK; [o1] line identical to o1c's (12/114 ordered-id near ties, worst rel 5.0e-03).
- 0586 spans (v2bw4 / o1c / rw_o1c / v2bw4): d1s 79.9 / 77.4 / 76.6 / 79.5, d1f 85.1 / 82.9 / 81.7 / 85.3, v1s 103.1 / 100.6 /
  100.5 / 103.1, d16s 137.4 / 138.0 / 140.2 / 137.2, d16f 228.4 / 229.3 / 231.2 / 228.3. rw's own effect: o + pr at d1
  23.8 -> 22.5 (-1.3 us), v1 ~0, fused at d16 19.7 -> 22.2 (+2.5 us: at 16 tokens the routing warps' finalization + 4
  tokens each run past the pooler stream).
- 0587 A/B vs v2bw4: REAL WIN paired 0.9929 [0.9902, 0.9956] but REAL LOSS d16s 1.0210, d16f 1.0128; d1s 0.9522, d1f 0.9539.
- 0588 rw san clean (as o1c's).
- rw8 (make_rw.py o1c --t8 -> cand_rw8_o1c.py a5702a91): routing-warp epilogue only at M <= 8 (runtime switch), 9..16 =
  o1c's consumer path + barrier-2 verdict. Preflight vs o1c: WARN (structural: both paths compiled, instr +16-29 %,
  MEMBAR 12 -> 18 = the extra copy of the release / acq_rel sequence, none dropped); no spill, war 0; fused 92/94 and
  82/88 regs; WAR analyzer 0 unprotected (96 protected). Not localwarmed, not queued.
- Guard edits (KernelLab 29w): rw_jobs.sh 24b6bca6 (rw gate needs the base gate's GATE ALL OK + SOAKS OK), rw_san.sh
  d3865179 (+ RR on).
