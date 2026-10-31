# KernelLab: window C read (2026-10-31 ~08:30 CET)

Part 1-2 were written from the raw files (scorer.log, compare.log, run.log, pt/, analysis.txt, verdict.json, README.md, judge prepare logs) BEFORE reading T3_read.md. Part 3 is the comparison.

## Top (needs Yannic)
- By the pre-registered rules both tests did not pass, so under "submit stack10 only if both pass": no stack10 submit, v2bw4 stays. Agreed.
- The K=30 FAIL says nothing about the submit file: it comes 100 % from the LAB-only side s10on, which ran a different path (RR OFF / O1 OFF) after a cold 209 s check tripped the prepare deadline. Even that wrong path picked the SAME experts; only router weights differ by <= 1.5e-8 (fp32 last bits).
- The d32-sliding loss is real but small: +0.35 % on 1 of 12 shapes, about +0.03 % on a 12-shape geomean, against the window-B aggregate of about -1.75 %. Whether that should block stack10 is a rule-interpretation call for Yannic (see 2.3).

## 1. K=30 skew rate test (MEASURED)
- Localization: alt-row counts per side are s10on 30/30 in all 6 cases; s10def and s10off match the OLD sides' rows and rates in every case (S8: s10def = O1-on row like s9on/s8d/s9onB, s10off = O1-off row like s9off/s8doff; U9 s10def 1/30 vs OLD 0-3/30; S16F s10def 4/30, s10off 4/30 vs OLD 2-5/30). Drop s10on and nothing fails.
- Cause: run.log for s10on (first side loaded): "moe vs Marlin check" t=22.5 s -> 231.7 s, then `[path] T <= 8: O1 OFF, RR OFF ...; T 9..16: RR OFF` and `[np2] v18 skipped at 232s (deadline 150s)`. The np2rr/O1 check lines are absent. Later sides prepared in 0.9 s. The per-call records confirm o1=False, rr=False on all 180 s10on calls.
- What the wrong-path row is (my own check, s10on vs s10def, case S9, eager call 0): `ids` and `rids` bit-identical; `rwts` differ in 27/72 entries, max |d| 1.49e-08; hidden max |d| 0.0156 (bf16 ulp-scale), stream max |d| 0.019. So the RR-off epilogue rounds router weights differently; no routing change.
- Validity: the test as run is a valid FAIL by its own rule (inputs identical, 1440 eager calls checked, 0 invalid), but the s10on arm violated an unstated precondition (intended path). The harness checked path consistency within a side, not against the expected path.
- What it shows: the submit file s10def has no measurable stack10-specific router nondeterminism at K=30 (rates equal OLD). What it does not show: it cannot clear B1.3 by re-cutting; that needs a new prereg + rerun.

## 2. Balanced d32-sliding A/B (MEASURED)
- Valid: 12 ab + 12 aa blocks, 6 AB + 6 BA each, A/A pooled -0.029 % [-0.074, +0.015], A/A order effect 0.000 pt.
- ab: AB +0.565 % [+0.494, +0.637], BA +0.143 % [+0.036, +0.249], pooled +0.354 % [+0.204, +0.504]; abstat v2.1 1.00354 [1.00202, 1.00506] "REAL LOSS". Verdict STACK10 by the prereg.
- 2.1 Reading: stack10 is slower at d32 sliding in both orders, and the order effect (+0.42 pt) is stack10-specific (absent in A/A). So it is state left by the first-loaded candidate that costs stack10 more, not a harness artifact. Mechanism untested.
- 2.2 Judge relevance: the judge loads one candidate per process, so neither order is the judge situation. If the order effect is "state left by another module", BA (+0.14 %) or even less may be closer to the judge. CLAIMED, untested.
- 2.3 Score math (CLAIMED from window B numbers): one shape at +0.35 % moves a 12-shape geomean by about +0.03 %; window B aggregate was about -1.75 % for stack10. Net stack10 would still be about 1.7 % faster on decode if window B holds. The README's own table says verdict STACK10 means "localisation work justified; the gate B1.1 stands" - it does not by itself say the aggregate win is void. Whether "both pass" was meant to block a 0.03 % per-shape cost is Yannic's call; I flag it, I don't decide it.

## 2.4 Robustness finding (MEASURED dev box; judge logs)
- stack10 (and our other decode files) silently fall back to a slower path when prepare runs past NP_CHECK_S / NP2_V18_S. Judge logs (b51f1ab5, stack8d 7b0386c2, v2bw4 x2) finish checks at about 88-100 s with full path, so ~70 s margin; a 209 s cold check like this box's would trip it. Worth a loud log line and knowing the judge's prepare limit before changing the deadline.

## 2.5 My recommendation before Nov 4
1. No stack10 submit under the current rule. v2bw4 stays.
2. Desk-only, now (no cost): add a hard path gate (INVALID if a side's `[path]` != expected) and a throwaway warm-up load to skew10_rr.py and ab_block.py, as new reviewed files.
3. Put one decision to Yannic: (a) keep the rule as is -> stop stack10; or (b) treat d32 sliding as a known +0.03 % aggregate cost and only rerun K=30 with the path gate under a v4 prereg (about 10-15 box-min), submit if it passes. I lean (b): the cheapest round that answers the only open correctness question; the carveout/localization work for d32 (T3's 2a) is worth ~0.03 %, not worth box time before Nov 4.
4. Power falsifier: lock 1410 (supported step), gate on read-back. Low priority.

## 3. Comparison with T3_read.md (md5 d83dfa0e)
Agree:
- Both verdicts as computed; no submit under the rule; v2bw4 stays.
- FAIL localized 100 % to s10on; s10def/s10off match OLD; cause is the deadline-skipped RR/O1 checks after a 209 s cold check on the first-loaded side; harness dropped the window-B "wrong path" gate.
- d32 result is valid and a real stack10 effect with a stack10-specific order interaction.
- Cold-start fallback is a real robustness item; judge logs show ~70 s margin.
- Harness fixes (path gate + warm-up) and the power-falsifier fix.
Disagree / differ:
- T3 calls d32 sliding "the only real blocker" and proposes localizing it with a causal carveout arm before a rerun. I think its size (+0.35 % on 1/12 shapes, ~0.03 % aggregate) makes that poor value before Nov 4; I'd put the rule question to Yannic and, if he allows, spend box time only on the K=30 path-gated rerun.
- T3 lists (b)+(c) at 30-40 min; with (c) dropped (the 12-shape A/B already exists from window B) it is about 10-15 min.
T3 missed / I add:
- s10on's distinct row has identical expert ids; only rwts differ at <= 1.5e-8. So even the fallback path does not change routing.
- Order effect means neither AB nor BA is the judge's one-module situation; BA (+0.14 %) may be the closer estimate (untested).
- The README's own STACK10 row says "gate B1.1 stands", which reads as "aggregate win unaffected"; that wording should be checked against what Yannic meant by "both pass".
