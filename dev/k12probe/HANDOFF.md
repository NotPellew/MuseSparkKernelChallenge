# k12probe (29r P1 + P2). HANDOFF

Owner: Opus #1, from 2026-10-29. Measurement only. Plan: dev/research/GROKBOT_answer_2026-10-29r_12bit_plan.md.

## Files
- `make_k12v18.py` -> `k12_v18.py`: verbatim v18 m32w pieces (MIT notice kept), from v18_inflated_source.py.
- `k12probe.py`: kernel family k12p<ARM, CN, PF, WAIT> + m32w / m32v (P2), the R = 128 c12 packer, run / ncu / warm / smoke.
- `sass_check.py [hopper|smoke]`: judge nvcc 13.0 device compile, ptxas -v, SASS counts -> results/sass_*.json.
- `job.sh`: the box job (run + ncu + SASS of the built .so) -> h200/results/k12probe/.

## Log
- 08:50 UTC 10-29: built; 0 spills / SETMAXREG kept / wait1 has one DEPBAR 0 (final drain). localwarm k12p_87e91f88d049 pushed.
  Fixed before queueing: producer warp -> producer warpgroup + setmaxnreg (168-reg cap, 524 B spill); arm 3 dead-code (no sink).
- 08:53 UTC: `opus-k12probe` queued at the END of next_window. Local sm_120 smoke (arms 1-3) waiting on the GPU lock.
- Next: read K12_DECIDE lines; D1 only if rule (iv) says go. MoE holes take priority (orchestrator 09:45 CET).
- 09:15 UTC: FINAL for the queue: k12probe.py **f9d6cb72**, build **k12p_c2f0e6d05e38** (localwarmed + pushed), slot 30m, #HOLD
  (KernelLab NO-GO for now). Changes since 6e7cd8c4: (1) ring waits = mbarrier.try_wait.parity.acquire.cluster + 1 us suspend
  hint (zg v4 form); (2) a config whose warm-up launch takes > 2 ms is skipped (err 2); (3) smoke-only K12_NOMC define (0 in the
  H200 build; the source text change is why the md5 / build hash moved).
  sm_120 smoke: multicast CN2 / CN4 ~1.1-2.3 s per launch with or without the hint; the SAME cross-CTA ring protocol without
  multicast (K12_NOMC=1) runs normally (CN2 80-108 us, CN4 137-175 us, err 0) -> the protocol is sound; sm_120 multicast is slow.
- 09:37 UTC: box 0591 read (results/k12probe_0591.json / .log). **D1 NO-GO, P2 NO-GO** (dev/kb/bf16_proj.md B-K12-P1 / P2):
  loads-only tops out at 2.38 / 2.60 TB/s (register-staged planes, 48 KB in flight per SM); arm 4 42.4 / 28.4 us vs board 20.53 /
  18.91; wait 1 not serialized (+3-6 %); multicast arms invalid (1 us suspend hint per remote-completed wait); cluster 4 = 120
  CTAs per wave.
