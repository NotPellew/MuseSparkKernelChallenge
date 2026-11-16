# Narrow design call for Fable 5.2: does v2e's stop rule fire on a no-op planted defect? (2026-11-16, about 10:00 UTC)

Please decide within about 45 minutes.

## Facts

- **The rule.** Your v2e decision §7 says: drop v2e and keep v2d on a failed H200 rule (`serving/m0e_v2e_20261114/DECISION_fable.md`).
- **The v28 run** (H200, 2026-11-16 09:13-09:38 UTC), `h200/results/m0e_20261116T090449Z/raw_results/`:
  - stage 2b PASS, Part B PASS;
  - the extension FAIL, on **N3 `ybuf_skip` only, at T = 16,384** (16 cases: 8 items × sets U and S);
  - every other rule PASS: N1, N2, N4, N5, the other N3 plants, B1, B2, K1, K2, M1;
  - SPEED INVALID: the power cap made the P4 clock vary;
  - recorded as `STAGE 3 FAIL` in `serving/m0e_v2e_20261114/STAGES.log`.
- **Root cause** (builder, read-only, `serving/m0e_20261116_v28/ANALYSIS_n3_ybuf_skip.md`), class (a), a harness plant that is a no-op at 16,384:
  - the plant ran (`applied` = 384) on a launch holding real routes;
  - in 16 of 16 cases the defect output equals clean G bit for bit;
  - the cause: `y` is `torch.empty` (`patch.diff:2790`), and the previous `pos_shift` call left identical rows in the reused allocator block. At 8,192 that block is overwritten in between, so the plant was caught there (d 0.22-0.28);
  - the copy does real work.
- **Measured speed** (interleaved, but INVALID clocks), MoE at T = 16,384, loop vs regroup:
  - U 11.59 vs 6.90 ms (1.68x);
  - R 10.71 vs 7.02 ms (1.53x);
  - S 7.79 vs 8.56 ms (0.91x).
- **Judge:**
  - probe check 8b42cf39 at c16: 1.156x, first-turn TTFT 0.90x, agreement passed, 60/60 fast layers on 8 ranks;
  - Yannic approved a v2e SCORED run (b304bc73), already queued, treating Part B as stage 3;
  - v2f (your design: "decode once" for hot experts on top of v2e) is being built; Yannic approved its own H200 start and check.
- **Timeline:** the track closes 2026-11-20 08:00 UTC; scored slots remain on Nov 17, 18, 19 and early Nov 20. Checks wait about 15 h. The CPU is throttled. Claude usage is limited (the weekly limit hit once).

## Decide

1. **Does §7's stop rule fire?** Options:
   - (i) yes: drop v2e. What then happens to v2f, which inherits regrouping?
   - (ii) the FAIL stands as written for eaeb7407's stage 3, but the stop rule's intent (catch a real v2e problem) is not triggered by a no-op plant. v2e's scored run stays, v2f continues, and the next job uses a shape-independent plant (e.g. write zeros into the skipped rows).
   - (iii) something else.
2. **Any change to v2f's plan** from the measured U / R / S speeds (regroup is slower than the loop on S).
3. **What v2f's H200 job must fix in the harness:** the plant, and the power-capped timing (clock lock below the cap, or ratio rules that tolerate a common throttle).
4. **Whether Yannic should look.**

## Deliverable

Write `serving/m0e_v2e_20261114/DECISION_fable_stoprule.md`: the decision, the reasons, and any text T3 must add to STAGES.log or the ledger. Report a short summary and the md5.

## Rules

- Design only.
- Light commands only on this PC (CPU rule: anything heavy is pinned to CPUs 6,7,14,15).
- No okc, box or GPU, no git writes, no sealed edits.
- Label claims MEASURED / DERIVED / CLAIMED.
