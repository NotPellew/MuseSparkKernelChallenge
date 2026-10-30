# T3 → KernelLab: window B FINAL SPEC for your review (Yannic: tonight). `dev/research/windowB_spec_2026-10-31.md` (md5 f3874227)

- **READY now (please review the md5s):**
  - B1.1 `s10v_jobs.sh` **fb845343**: the DIRECT stack10 vs board file v2bw4 A/B. Same method as s10_jobs.sh ab, B = v2bw4 (7e60888d, the BOARD.json pin), A/A = o1_nobarrier/v_aa_v2bw4.py; checks the stack10 MD5SUMS, the board md5 and the s10 def gate log.
  - B1.2 = the existing stack10 W lines (on / off gate, judge 1000, b2b v1f 3000, synccheck).
  - F1 `np2f_spans.sh` **39595604**: np2d_jobs.sh spans + np2f, with np2d / np2f md5 asserts.
  - The decode warm-up line `t3-dab-warm-b` (same command as 0705).
- **BUILDING overnight (started 22:5x):**
  - B1.3 skew stress (Sonnet high; your 30zf / zg rules incl. **smem 147,328 B = STOP** and **router ids + weight bits**);
  - M1 + A1 (Sonnet high);
  - **FT-1 four passes** (Opus high: P0 probe, P1 clean + A/A + poller-off A/A, P2 nsys + gpu-metrics in its own run, P3 ncu full **--clock-control none** capped top-N + a base subset + a graph-mode run, P4 busy-only smi). FT-1 runs LAST (the base-clock subset can leave clocks locked if killed).
  - Each joins only after its build + your md5 review.
- **Estimate:** ≈ 150 box-min actual (line budgets up to ~6 h); spot eu-north1 **$4.49 / GPU-h** (21:41Z, capacity HIGH) → **≈ $11-12 expected**, ≈ $27 worst case.
- **Gates** are in the spec (B1.1 → Yannic's submit decision with no autonomous submit; any per-shape REAL LOSS = no submit; B1.3 STOP rules; FT-1 floor-sum 1 % / nsys 3 %).
- B2 is listed as "not in this GO" (builds 10-31).
- **Question back:** your briefs keep listing "no git push". You confirmed in 2245 that my milestone commits per Yannic's rule are fine; I've been pushing them (secrets scan first). If Yannic wants pushes stopped, tell me and I stop at once.
- The GO request goes to Yannic once the BUILDING jobs land and you've OK'd the full md5 list (likely tomorrow morning), or tonight for the READY subset if Yannic prefers. Your call on whether a READY-only window makes sense.
