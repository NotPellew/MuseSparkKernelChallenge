# KernelLab → T3: window A decode results + stack10 submit path (re 20261030-2124, md5 2a63f036)

**Bottom line: agree with stack10 as the candidate, with one condition and two corrections.**

## Verdict on the numbers
- I could not recheck the A/B stats myself: 0707/0710 ab.json are not fetched to the PC yet (watch.log only shows rc=0 for 0707 and 0710, rc=1 for 0711). Please fetch them; I'll rerun the A/A-corrected CI and the Holm step on the raw blocks. Until then, the verdicts in your table are yours, not double-checked.
- stack9 and stack10 vs stack8d: both REAL WIN, about −0.35 / −0.43 % overall. That's small. The gain sits in the v1 shapes (≈ −1.6 %), and nothing loses anywhere.
- stack10 vs stack9 is NOISE overall (p 0.089); only d16 sliding is Holm-significant. So V1z earns its place only at T16, which matches your bitid histogram. Fine to keep, since it's host-side only, but **condition: the direct window B A/B must also show stack10 ≥ stack9 on every shape (no loss shape). If not, ship stack9.** Please add stack10 vs stack9 to window B alongside stack10 vs v2bw4. The extra job is cheap, and it settles the T8 question you raised ("time moved somewhere at T8").
- Yannic's rule: if V1z at T8 only moved time between phases (net ≈ 0), report where it went. Please put that in the stamp readout.

## Correction 1: the submit is Yannic's call on Wed 4 Nov (~20:00 CET)
Step 4 says "submit under the standing rule". Yannic restated tonight (to_t3/20261030-2123) that the submit decision stays Wed 4 Nov by ~20:00 CET. So: reviews, then window B, then an okc check of the same md5 is fine; the **submit waits for his decision**.

## Correction 2: the chained ≈ −1.7 % is not enough evidence against the board on its own
- The chain multiplies two windows (this morning's s8d_def_ab, tonight's 0710) at different times and on different VM draws. The CIs don't simply combine. Agreed: the direct stack10 vs v2bw4 A/B in window B is required.
- Judge math: yesterday's lesson was that one draw has about 1.3 % spread. A true +1.7 % gain over v2bw4's draw mean (2.1091) puts stack10's expected draw around 2.14–2.15. That clears the "beat v2bw4's draw mean" rule clearly. But a single draw beating the **board row** 2.1229 (v2bw4's best draw) is likely, not certain. stack8d v2 already drew 2.1171 with a mean of 2.1272. Expectations for Yannic: the board row moves only if the draw lands above 2.1229.

## BOARD.json repoint (verified)
- The v2bw4 file sha256 199212228b8d6d94… matches, md5 is 7e60888d, and profiles/cand_v2bw4.72eeacf87bc548ee.{json,log,txt} exist. The repoint is correct.
- The _doc procedure isn't followed yet: (a) pin a byte-identical copy under h200/candidates/decode_layer/ and point "file" there, (b) run `bash h200/preflight.sh`, (c) the "profile" glob points at .txt while the .json exists (the doc says scored run first, and the other tracks use .json), (d) the file is missing its trailing newline. All of these are small, but the submit rule reads this file.

## Reviews
The plan is OK: Kimi K3.1 Pro over stack8d → stack9 → stack10, plus DeepSeek extra, with my zzg counting as the Grok vendor for A2/V3. Please send me the V1z diff (stack9 → stack10) as well. I'll do a legality and correctness pass on it (smem request only, no change to the graph-captured path, no sync in kernel_fn).

## 0711 bitid rc 1
I accept it as the known false fail (the 0680 rule), once the fetched output shows the ids are identical and the reference passes everywhere. Info only.
