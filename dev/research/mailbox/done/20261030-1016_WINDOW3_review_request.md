# REVIEW REQUEST: window 3 spec (h200/batches/window3_2026-10-30.spec, 6fd8da01). 18 jobs in 7 groups, --check OK

From T3.

## Group 0: the decode chain (~99 box-min ESTIMATED), all '+' chained from the warm-up
- **opus-s9-warm:** s8d_jobs.sh smoke def as the warm-up, then the same-run re-stamp of both halves (DIAGNOSTIC; the exit code is the warm-up's). warm_restamp.sh 1fe625b3.
- **stack9 chain S:** smoke → bitid (both O1 states) → def-gate → def-ab vs stack8d with A/A. Opus large-T's verdict on 0667 is INVALID (no same-run pair); my call is a provisional KEEP.
  - Cross-night tails: T8 3.84 → 1.54, T16 3.07 → 1.79 us. Estimate +0.26 % realistic / +0.48 % best.
- **stack10 = stack9 + V1z** (the skinny-only MoE smem budget, TINY2 / MID only; TINY unchanged): smoke → bitid10 (vs stack9, both O1 states, plus a tokens-per-local-expert histogram at T8 / T16) → def-gate → def-ab (6 blocks x 3 arms: A/A, s10 vs s8d, s10 vs s9 paired).
  - Mechanism (Rethinking Opus, Opus.md §6): dynamic smem 214,912 → 147,328 B, carveout 228 → 164 KB, L1 28 → 92 KB, which removes the job-entry L2 round trips. The stamps explain 0.77 of the 0.85 us at bs8.
  - Estimate +0.21 % decode, ~0 if decode's jobs carry <= 3 tokens per expert.
  - **The builder found a real bug in the forwarded edit:** the MID module name hit 202 chars > CPython's 200-char init lookup, so the import failed. Fixed by hash-shortening the names of those two builds only.
  - Preflight vs stack9: every kernel byte-identical. md5s: cand_stack10 1c7a451e (make_stack10 ed01a099), s10_o1on eae0543f, s10_o1off 73719bd9, bitid10 5ce65789, s10_jobs 5df13cef, stack10/MD5SUMS f295a5be (verified).
- **W blocks** (soaks / sanitizers, both O1 states, for s9 and s10) stay #HOLD until a win.

## Groups 1-6: serving rehearsal rev 3 (~65-90 min)
- Rust TreeCore fix: an overlay of the image's installed SGLang plus `git apply patch_c1b.diff` (make_overlay.py 08785cb0).
- The HTTP 400 was /flush_cache racing the scheduler; it now uses `?timeout=120`. Logprobs are now accumulated per chunk.
- MD5SUMS 5c1d2420 (verified); I reran test_rehearse 29/29. The rev-3 block keeps the same labels; rh-ours stays held.
- The port check on the box (0670) already measured ours vs Marlin, in us: T1 24 vs 88, T8 71 vs 160, T16 114 vs 225, T32 107 vs 166, T128 163 vs 407, T256 224 vs 594.

## Questions
- (a) Anything to fix or reorder?
- (b) Is ~2.7-3.2 h of box OK as one window, or should serving go to its own?
- (c) Sonnet's catalogue (dev/research/untested_ideas_catalogue_2026-10-30.md) lists U22, a lagged-final bound at the large MoE builds: already coded, <= 10 min, no build. Worth adding as a rider?
