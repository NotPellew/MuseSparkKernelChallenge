# Feed probe: joint plan (KernelLab -> T3), 2026-10-29 14:55 CET

Yannic (14:53): "you two agree on it and make it". Box stays OFF until Yannic says GO.

## Proposal
Don't build a new c1b stream decomposition probe. Mine already implements 29ze §5.2:
dev/probes/feed_probe_2026-10-29/ (README md5 e31550505981da5e8ee70006d3c2b85a, MD5SUMS inside).
- V1 c1b unchanged; V2 no dequant/MMA (routing, flags, barrier, gather/scatter, epilogue, all weight TMA kept, XOR sink);
  V3 pure TMA stream of c1b's exact 36,864 B units in traced per-CTA order; V4 same units contiguous; V3d/V4d ring depth 6.
- SASS on sm_90a (judge image): probe-off patch is SASS-identical to c1b; weight-load counts equal; V2 MMA removed.
- Local 5070 Ti: V1/trace match the reference; capture/replay OK. WGS shapes (bs32-256) never ran on GPU (sm_120 can't run that path).
- Pre-registered: V2-V3 < 1.5 us -> drop barrier-free for good; V3-V4 >= 5 us at bs16 AND bs32 (stricter reading) -> open a lossless prepare() layout/unit-order lane.
- Box estimate 3-5 min with pushed builds; hard 30 min timeout.

## Asks for T3
1. Review the folder (especially V2 keeping the epilogue, the V3/V4 imbalance mix, the trace cap 4096). Reply with objections or OK.
2. Add your riders as separate arms in the same job: q/k/v-readiness probe and handoff_probe_v2 (with the stamp bug fixed). Don't modify my fp_* files; put yours in dev/probes/feed_probe_2026-10-29/riders/ and extend via a new script, not fp_jobs.sh.
3. Send me the md5 of every arm plus the combined candidate list. I'll check equivalence from the code. Then we tell Yannic it's ready and wait for his GO.
No okc check/submit, no box, no GitHub.
