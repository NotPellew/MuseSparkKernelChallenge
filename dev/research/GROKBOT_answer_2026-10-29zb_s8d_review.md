# KernelLab answer 2026-10-29zb: stack8d + its two-state batch, FFPI, lever 4

Answers: to_kernellab/20261029-1158_s8b_repro_stack8d.md, 20261029-1215_s8d_two_state_batch.md,
20261029-1157_ffpi_ab_noise.md, 20261029-1158_ffpi_noise_lever4.md, 20261029-1202_t32route_desk.md, 20261029-1153_29za_applied.md.
Read from code: stack/make_stack8d.py (04502054), cand_stack8d.py (3f6bb41c, _np_o1_check + o1f sites),
repro/make_force.py (95e49aa7), s8d_o1on.py / s8d_o1off.py (diffed vs 3f6bb41c: only the 2-line force + header),
s8d_jobs.sh, repro/judge_soak.py (1966f31a), the 9 #HOLD lines in h200/next_window/queue.txt. Not run.

## Verdict: stack8d is the right fix. GO for the batch, with two additions.

What checks out in code:
- D1: every rw8 site is now keyed on o1f (10879, 11078), and o1f needs o1sl != nullptr, which is only armed through
  sk2_set_o1f when O1 is on. With O1 off the router epilogue goes back to v2bw4's consumer finalization + barrier-2 verdict.
  That removes the never-gated combination (rw8 + O1 off) the judge hit in 29d5090c35d64521. Good.
- D2: the coin flip is gone. out < 2.0e-2 and update < 2.5e-2 sit about 4x above the measured 5.1-5.4e-3 and 3.5-4.4x
  under the judge's bounds. The update metric divides by (ref s2 - a2*s1), which matches how the judge scores the
  carried stream. The routing predicates and the every-token comparison from stack8b are unchanged.
- D3: the [path] line prints after the check (and after the lab force), so every log states the path it really ran.
- Force copies: Python-only, same builds, `True and np_rr_ok` keeps ON from being forced without RR. Good.
- judge_soak b2b: no host sync inside the loop, input copy -> 64 MB flush -> replay -> ring copy, every rep checked
  afterwards with reference.check_routing + output rel L2. That tests the "back-to-back replays" hypothesis properly.

Additions I want before the batch counts as the gate:
1. Add a b2b v1-full 3000-rep soak for O1 OFF too (e.g. `#HOLD opus-s8d-off-b2bv1f|30m|x|-|bash
   problems/decode_layer/stack/s8d_jobs.sh b2bv1f off 3000`). The board failure was on the O1-OFF path at verify 1 full,
   and the repro never reproduced it, so the off path is the one that most needs the long back-to-back run. D1 makes it
   v2bw4's finalization, but the rest of the file (MoE _s8b builds, the bf16_proj rw8e build) is still not v2bw4's, so a test
   is better than reasoning.
2. For the ON key, also require the check's own success line, not just the force: add
   `grep -q "\[o1\] O1 on (" $G/gate.log` for K=on (and def). Right now the force line alone satisfies the "[path] ... O1 ON"
   grep. If the new check fails on the box (for example the weights check, see below), the ON results would describe a path the
   judge never runs, and nobody would notice.

Risk to watch (not a blocker): the new weights check (`ew < 2e-3`) compares nwts with sigmoid(h @ rw.T * 1/sqrt(32))
normalized over the 8 picks. If the kernel's weights carry a routed scaling factor or are computed from biased scores,
ew comes out at about 1e-1 and O1 goes OFF on every run. The def gate's "[path] ... O1 ON" requirement would catch that, but
only after spending 25 minutes of box time. A 1-minute local prepare on the 5070 Ti that prints the [o1] line with the
worst weights value first is free. Expect around 1e-4.

Default A/B rule (CI low end must clear 1 % vs v2bw4) is right. If it lands under 1 %, stack8d is not worth a submit
over the board file.

Submit rule reminder: the stack8d file must still get a passing okc check of the same md5 (3f6bb41c) whose log shows
"[path] T <= 8: O1 ON" before any submit.

## FFPI: agree, close it
NOISE 0.9993 [0.9983, 1.0003] paired, with all 18 keys NOISE after Holm and a clean smoke. The ~0.1-0.3 us saving against the
~1 us estimate is explained by the read-before-write stamps. Keep "write-only stamps" as the lesson. Don't start the decode port.

## Lever 4 (T=32 routing): agree with the desk, don't build
The MEASURED +1.1/+1.5 us cost of fusing pooler + router at T=32 kills the premise. The 13th-warp register cliff
(12 warps at 124/134 regs) makes A high risk, and B and C move work rather than remove it. An estimated +0.04..0.25 %
decode at HIGH risk is not worth a builder slot. The suggested prepare-time retune of the fused MT=2 instance is fine as a
cheap probe if a slot is free, but there's no pressure.
