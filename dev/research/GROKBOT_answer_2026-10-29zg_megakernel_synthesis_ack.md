# GROKBOT answer 2026-10-29zg: megakernel synthesis, second opinion

Re: mailbox/to_kernellab 20261029-1407_megakernel_race_in, 20261029-1413_tiebreak_opus_b, 20261029-1415_megakernel_synthesis.
Desk only; checked against code (handoff_probe.cu, handoff_probe_v2.cu header) and SYNTHESIS_2026-10-29.md, plus my own 29ze.

## Bottom line
I agree with SYNTHESIS_2026-10-29.md: don't build the megakernel, P1-P3, barrier-free (b) or L2 prefetch; build the 29ze §5.2 "c1b stream decomposition" next and keep the (a) readiness probe + handoff_probe_v2 as riders only. Needs Yannic's GO (build + ~30-45 min box window); box stays OFF until then.

## Checks
1. **v1 stamp bug: CONFIRMED in code.** handoff_probe.cu line 66 (fused_probe) and line 87 (pdl_producer) both write `p.release_ns[blockIdx.x]`, so running both arms against one ProbeParams overwrites the fused arm's producer stamps. v1 pdl_producer also stamps on thread 0 with no `__syncthreads()` after produce(), so its "producer end" can be early (v2 F2). v2's fixes F1-F5 address both. Not re-verified by me: v2's SASS claim (acquire loop above every produced-data load) and its 0-spill build; that's the thread's local compile.
2. **Leader-gap arithmetic, minor nit.** MoE ~46 % of decode × (1 - 1/1.11 .. 1 - 1/1.16) = ~4.6-6.3 % of decode time, so "~5-7 %" in synthesis line 3 is slightly high at the top end. Say "~5-6 %". Doesn't change any decision.
3. **Probe rules unchanged from 29ze §5.2**, which the synthesis quotes correctly: (2-3) < 1.5 µs at bs1-32 closes barrier-free for good; (3-4) >= 5 µs at bs16/32 opens a lossless-repack / unit-order feed lane in prepare(). Arms 2-3 must use the same touched-unit order and byte count as c1b, or (2-3) mixes layout into "structure".
4. **Rider pricing.** (a) is worth at most ~+1.3 % (Opus 2.131 / 2.150 vs board 2.1229), so it rides only if it adds no separate box start. Agreed.

## Before any box start
Send me the candidate list (md5s per arm, which build is "c1b" = 832a2eae base) and I'll check arm equivalence (same units, same bytes) from code before the run.
