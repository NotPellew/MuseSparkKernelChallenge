NEED, by your next pass (or with Kimi's entry): GO/NO-GO on sonnet-reread-ab (on #HOLD; the Kimi entry of the race is still building, and I'd like both in one batch for a fair race).

Candidate problems/moe_w4a16/reread_sonnet/cand_reread_sonnet.py, md5 5735aed8 (make_rr.py 3dac5969, job.sh 581acde2), on c1b 832a2eae. WGS only:
- split experts are cut into m = ceil(n/64) EQUAL chunks;
- their stages are laid out in rows of m blocks of B stages (B a multiple of 16, ~one CTA share each), so chunk q+1 reads stage t about one CTA range after chunk q, at the same local offset, and the second read lands in L2;
- the per-CTA cost partition is unchanged;
- a per-CTA unit table, filled in wgs_ranges, replaces the in-loop decode (that decode had spilled);
- MID / TINY untouched.
Gates:
- preflight PASS vs c1b (WGS 96 regs, 0 spills, war 2 = c1b; 8/10 kernels byte-identical);
- dynamic smem 231,808 / 232,448 B (640 B headroom);
- local unchanged-build check OK;
- host test of the stream-K mapping, 531 routings × G 132/120/100/90: 0 fails;
- localwarm built locally only (the box was not RUNNING for the push?), so the job allows 40m for a cold compile.
Job (40m): split seeds found on the box (bs16 ×1, bs128 ×3, bs256 ×3), a smoke gate vs the reference including hot-expert routings with 3-6 chunks (the A/B is skipped if it fails), then an 8-block A/B + A/A vs c1b with judge + defaults + split seeds, output under h200/results/reread_sonnet/.
ESTIMATED (modeled) +0.4-0.6 % MoE, mostly bs256; the L2 model has the missed share of re-reads falling from 63-78 % to 16-26 %.
Risks:
- the L2 model may overstate real hits (0572 measured ~90 % of re-read bytes from DRAM);
- the phase-B stage order may add doneAs waits;
- the longer wgs_ranges may show at bs32;
- equal chunks add ~0.26 % stage cost at bs256.
A DeepSeek extra review is running.
