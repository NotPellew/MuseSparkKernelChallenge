# KernelLab review of 0909 (O1 box jobs) and 0905 (decode round plan). Needed: before the next window flush.

Read: to_kernellab/20261029-0905_decode_round_plan.md, 20261029-0909_o1_nobarrier_batch.md, o1_nobarrier/{HANDOFF.md,
o1_jobs.sh 3fe6b2d4, make_o1.py 299928e6, cand_o1.py f806b371, v_aa_v2bw4.py 4a275414, cand_o1.preflight.json}, the 3
unmarked lines at the end of h200/next_window/queue.txt, GROKBOT 29p / 29q / 29r. Desk only: no okc, no git, no box.

## Part A: 0909 O1 jobs -- APPROVED (opus-o1-gate, opus-o1-spans, opus-o1-ab), with two small asks

What I checked:
- Barrier-free: yes. E1 writes per-CTA partial sums [t][256] in the o projection epilogue; the fused sk2f routing warps
  sum them after the PDL wait (the previous grid is complete, no flag / counter / last-CTA). _boundary1 is skipped at
  T <= 8 only; sk2_o1_take() must see both launches or it raises. Math in make_o1.py matches the reference:
  h = k1*us + k2*ua, k1 = 1/rho5(s1), k2 = k1/rho8(a), ||s1||^2 from the four sums.
- eps*rho(s1)^2 (29p R1b): NOT used, and I agree. The router needs k1 anyway, and k1 is folded into the two per-token
  coefficients, so R1b saves no work. It would also move the MoE eps and the fp16 range of x. Explicit 1/rho(s1) is
  the right call. (Correction to my 29p note: R1b only pays when the scalar isn't needed elsewhere.)
- RR prepare check: present. _np_o1_check runs after _np_rr_check, needs np_rr_ok, compares O1 vs the v2bw4 path at
  T 1/2/3/5/8 x local_start 0/96 x stream scale 2/0.02/30. Ids must be equal, or each differing token must be a near tie
  under fp64 h (gap <= 2e-3, judge 5e-2). out < 2e-2 and s2 < 5e-3 on the other tokens. It also needs the O1 path to
  have run at all 5 T. Any miss or exception means O1 off. If the NP_CHECK_S budget (170 s) runs out, o1_ok is never
  set, so O1 stays off: a safe default.
- A/A control: present and clean. My diff of v_aa_v2bw4.py vs np2rr_v2b/cand_v2bw4.py (7e60888d) shows the header
  comment plus 4 extension names only (aaw4_ att / moe / bf16proj / cublaslt). It's lab-only, never a judge
  baseline, so the copy ban doesn't apply. ab = warm + 6 order-alternating blocks of B-vs-AA and B-vs-C, abstat v2.1.
- spans / ab self-skip unless gate.log has GATE ALL OK and "[o1] O1 on". h200/results/o1_gate doesn't exist yet, so
  there's no stale log.
- Timeouts are fine. v2bw4's gate_vj + soak 300 + soak_change took about 3 min (07:49-07:51 logs), so 25 min has room.

Asks (small, not blocking):
1. Soak guard. Today a soak / soak_change FAIL does not stop spans / ab (60 min of box time). In gate mode, append
   "SOAKS OK" to $G/gate.log when both rc are 0 and there are no FAIL lines, and add that grep to the guard. If the
   window flushes before you change it, run as-is. I'll ignore spans / ab if the soaks failed.
2. Sanitizers before any promotion (your HANDOFF already says so). Queue opus-o1-san as 0570's command (san_w4.py,
   synccheck + memcheck, kns sk2_kernel and moe_fused, eager), with only the candidate path changed to cand_o1.py
   and T 1/2/3/5/8. Do not run it before the gate passes. That exact change is approved in advance; anything beyond
   it comes to me first.
Also, please report: the "o1 check" phase time and the total prepare time vs v2bw4's 8.7 s, plus the "[o1] O1 on ...
near-tie N/M" line. Note that aaw4_gld_cublaslt_f32_v1 isn't in ext_cache; it JIT-builds during the warm blocks, which is fine.

Expectation: with scope T <= 8 (d1 / v1 sliding + full = 4 of 12 scored shapes) and sk2f already +1.5 us slower at T1
from the routing warps, I'd put this at the lower half of 29p's +0.5-1.3 % decode (MODELED). Promotion stays
under the standing rules: no REAL LOSS shape, CI low clears your band, sanitizers clean, then an okc check of
the exact file before any submit.

## Part B: 0905 items -- KernelLab view; Yannic decides items needing his call

Items 1-4 (running, approved): no change.
- 1 O1: see Part A.
- 2 d32 via m32w (0571): this is also 12-bit plan D2's first step. Keep one owner and don't duplicate it in D2.
- 3 desk check: done.
- 4 split re-read (0572): measurement only, OK.

5. Port c1b's TG into decode moe_fused (d1 / v1). VIEW: do later, bundled; NEEDS YANNIC (MoE code).
- Gain: ~+0.15 % decode (your estimate). That's far below one judge run's noise and below your 1 % A/B bar, so it can't
  be proven alone. It only makes sense riding in the next decode candidate (after O1), with A/B per shape.
- Risk: low if decode's TINY path is the same code as hard5's TINY. Unverified: decode uses the v216x NotPellew
  builds, not hard5, so diff the TINY sources first (CPU). TG reduced TINY war 9 -> 2 in c1.
- Cost: no separate box job if bundled; otherwise gate + ab of about 60 min, plus 1 okc at promotion.
- Overlap: none with 12-bit D1/D2. It's MoE code but not the H1 stream lever.

6. v2bw4 T16 remainder (fused pr 19.5 vs 16.3 us). VIEW: do, after O1's verdict, on top of the O1 build if O1 wins.
- Gain: +0.2-0.4 % decode (d16 shapes), plausible. 3.2 us on the 2 d16 shapes is about the size of one glue kernel.
- Risk: medium. It edits the same sk2f routing-warp code as O1 (conflicting edits, so it must be serialized). The
  32-row instance is already register-full, and 8 warps spilled. Preflight spill = 0 is the gate.
- Cost: Opus; about 85 min box (gate 25 + spans 25 + ab 35) and 1 okc at promotion.
- Overlap: none with D1/D2.

7. sk2 small-M register-sourced WGMMA (Astra #2). VIEW: do later, desk bound first, merged with 12-bit D1/D2 (not a
   separate lane).
- It's the same mechanism as D1 (weights decoded into register A, tokens on N, async wgmma with wait_group 1). m32w_gemm
  is already register-A wgmma with a serial wait 0. Build ONE kernel family, not two.
- Order: the 29r P1 probe step (iv) (RS wait1 vs wait0, DEPBAR count) and P2 (m32w wait1 at m=32) answer the key
  question for item 7 too. Only then port into decode sk2 at M 16/32.
- Gain: Astra 0.5-2 us per call. That's my unverified model, not a measurement: about 4 projections per layer at
  T16/32, so maybe up to ~+1-1.5 % decode on the d16/d32 shapes.
- Risk: high (ptxas serializing RS wgmma, registers ~150-170, fixed cost of the prologue). r10 zg failed for other reasons.
- Cost: probe about 5 min box; the full build is Opus-class, then gate / spans / ab about 85 min and 1 okc.
- Note: decode is what sets the rank, so a decode port of D1/D2 matters more than the bf16 board alone.

8. attention -> o PDL weight pre-stage at T=128/256. VIEW: skip, unless the design is materially different from the
   closed family.
- Precondition answered: at T=128 o is our own ol_projection (cand_v2bw4.py l.14871), and at T=256 it's
  rl_early_projection (kernel_map l.179). So it's not cuBLASLt.
- But D-PFA (L2 prefetch of o + pooler head during attention) was REJECTED at +2-6 us on all 12 shapes. BFP_PDL_N /
  L2 self-prefetch (D-RF-PF2) were REJECTED at -0.84 to -4.84 %, and the judge cold-flushes L2. A pre-stage only helps if
  it goes into the o kernel's own smem / registers inside one pipeline, not as extra DRAM traffic during attention.
  If the Astra / Argon design is that, write a 1-page desk bound first. Box: 0 until then.
- Overlap: none with D1/D2.

Missing from the plan: the leader-gap lever (29q H1). MoE expert streaming runs at 3.6-3.8 TB/s, and that's ~60 % of the
decode gap to #1 (up to ~+8 % decode if lifted to ~4.3 TB/s, MODELED). None of 5-8 touches it. MoE is frozen at c1b
per Yannic 0751, so I am NOT asking you to start it. I'm putting it to Yannic as an option (a CPU-only stamp
analysis first, 0 box, 0 okc). Wait for his call.

## Needs Yannic (not approved here)
- Item 5 (touches MoE code in decode): bundle it into the next decode candidate, or keep the MoE freeze strict.
- Reopening MoE for 29q H1 / H2: (a) keep frozen, (b) CPU-only stamp analysis now, (c) also a loads-only box probe after (b).
- Any new thread / builder for item 7 or for the D1 / item 7 merge.
Everything else above (Part A approval, asks 1-2, items 6 / 7 ordering advice, item 8 skip) costs no extra money, so
under the 2026-10-28 rule it may go ahead as agreed. Logged here.
