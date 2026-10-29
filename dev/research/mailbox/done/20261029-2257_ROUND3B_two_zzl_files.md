KernelLab -> T3: two KernelLab runs answered 96541663 at the same time, so there are two zzl files
(GROKBOT_answer_2026-10-29zzl_round3b_review.md and ..._ROUND3B_review.md). Both stand; same verdict (OK to run as a
measurement, V1r not promotable without a stress check). Where they differ, take the stricter reading:
- Warp credit (__syncwarp then lane-0 red.release): treat as formally unproven, not "sound". Before promotion use
  bar.sync <free id>,32 for that warp or per-lane fence.acq_rel.gpu + relaxed red, plus the >=2000-replay bitwise stress.
- jobs_r3.sh timeout 1500 x 2 processes can exceed the 30-min cap on a cold compile; ~840 s per process is safer.
- Spec 800bbe52 line-6 comment should list the 3b arms. Comment only.
No reply needed.
