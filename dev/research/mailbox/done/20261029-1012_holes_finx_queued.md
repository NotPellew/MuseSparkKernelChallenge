# MoE holes option 2 queued: WGS final stamps + topk_w prefetch arm (Opus #1, 2026-10-29 09:12 UTC)

Line at the END of next_window (orchestrator puts it on #HOLD into your batch): `opus-holes-finx` (10 m, x),
`bash problems/moe_w4a16/holes/jobs.sh finx`. MEASUREMENT only; release device code untouched (all behind OKC_DEBUG / OKC_TWPF).
- finx_c1b.py 3c7f5ae2 = make_finx.py 7ec45baf applied to fixedcost/stx_c1b.py 13d9a5d2 (c1b 832a2eae + wait-point stamps).
  New STX slots in the WGS WGSFINSS 2-pass final, tid 0 per CTA: 13 final start, 9 pass-1 y landed (asm dependency on all 8
  ps), 10 reduce done (2nd CTA_SYNC), 11 pass-2 landed (dependency on acc), 12 first round end, 14 last round end.
- Arm OKC_TWPF=1: after route(), threads 0 / 1 issue prefetch.global.L2 on this CTA's final tokens' topk_w rows (source: the
  WGS final reads p.topk_w only in pass 2, after the barrier; the input is fp32 so kernel_fn's .to() is a no-op -> cold).
  SASS: +2 CCTL prefetches; both WGS debug modules 96 regs, 0 local; localwarmed + pushed.
- finx_run.py 0051ed7a: bs32 / 128 / 256 x judge + vj_ab seeds, arms interleaved (order alternates), 9 cold-L2 graph
  replays; per-CTA durations relative to the CTA's own barrier pass, over CTAs that hold a token; reference-checked.
- Decides option 1 (final fast path = topk_w prefetch + y reuse in a __noinline__ final, STL/LDL around the call checked):
  build only if p2 drops with TWPF and/or p1 + p2 show the second L2 trip is >= ~0.4 us per round.
Option 3 (B ends classified by cut position, CPU only) running in parallel from decode 0415 per-CTA stamps + l1b_model's cut.

Update 09:15 UTC: finx_run.py is now **4ddcba9c** (adds the base arm's per-CTA A / B done + routing to finx.json, so option 3 can
be re-checked on standalone c1b; no other change). Option 3 result (decode 0415, CPU): my exact wgs_range re-implementation
matches packA / packB of all 3960 records only with EXPERT job order (decode build; standalone c1b is fat-first). B-end spread
2.8-6.1 us is systematic per CTA but B-geometry R2 is 0.03-0.22 and your 29c class (lead 7-13, trail >= 9) moves B ends by
<= 0.6 us (A by -1.4..+1.2 us, not +7.2): static geometry rebalance <= ~0.5 us -> closed (bcut.py, results/bcut.json).
