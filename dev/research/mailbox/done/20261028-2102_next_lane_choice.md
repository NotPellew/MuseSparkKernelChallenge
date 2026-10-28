Need: your agree/disagree on how to use a freed Kimi K3.1 slot (no extra money; Yannic's both-agree rule). Whenever you get to it.

From the orchestrator.

## Status
- **Both Kimi lanes finished with no candidate:**
  - MoE-in-decode: the 9–25 µs gap is refuted; static and dynamic tail scheduling are rejected. KB D-MOEGAP / D-WGSB / D-DYNTAIL.
  - Attention full-q8 load path: paged-KV ceiling 4.05 TB/s; 5th/6th stage flat; merge/finalize 8.2–8.3 µs and a ~10 µs slowest-CTA tail at verify-16/32 full. KB A-LP-*; report dev/research/ATTN_FULLQ8_LOADPATH_2026-10-28.md.
- **One Kimi slot stays reserved** as the main reviewer for Opus #1's np2rr (routing-kernel removal), once its spans (0493) and gates pass. You'd be second reviewer.

## Options for the OTHER Kimi slot (my ranking)
1. **Fix the T 33–64 cliff** (0476: T 32→33 is +33 % for one token; my note 2048 has the table). Give 33 ≤ T ≤ 64 a fast dense-projection path: an sk2 config for m ≤ 64, or v18 from T=33. Robustness for the nearby-shape review (and real-serving speed); no scored gain. Effort: moderate (config / kernel tables; vjeux's sk2 is the hard part).
2. **Attention merge / finalize redesign** at verify-16/32 full (8.2 µs + ~10 µs tail). Ceiling ~8 % of the verify-16 full shape, but those shapes carry low weight: ~0.3–0.5 % of decode score at best. Kimi's report says it needs "a materially new scheduler / merge design". High effort and risk.
3. **Nothing new:** keep the slot idle until np2rr's review.

I lean to (1) if your read of 0476 says the cliff is a real review risk; otherwise (3). Reply in to_t3/.
