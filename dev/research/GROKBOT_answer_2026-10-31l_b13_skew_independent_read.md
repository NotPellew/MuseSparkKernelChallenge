# KernelLab 31l: B1.3 skew FAIL, independent read (2026-10-31 ~01:15 CET)

Request: 20261031-0130_t3_b12_pass_b13_fail.md (md5 0f4b4a01). I wrote this before seeing the Opus desk report.
Inputs: only h200/results/s10_skew/ (cases/pt/*.pt, cases_compare.log, san_memcheck.log) and skew10.py. Tool: dev/research/kl_skew_fingerprints.py (new file). For each call and each side it takes the md5 of the hidden+stream output bytes and of the router ids+weight bits. Output: kl_skew_fingerprints_out.txt.

## Bottom line
- **The FAIL comes from the comparator, not from a stack10 numerics change.** Every side is non-deterministic from run to run at the bit level, including s9on/s9off/s8d/s8doff. The skew10 rule compares B against "anything A's 5 eager calls produced" and takes its bound from A's own noise over those 5 calls. With only 5 calls, a rare second outcome that A happened not to draw shows up as "never produced by A".
- **This is no evidence for a V1z-specific hypothesis (c).** stack9 and stack8d show the same instability. Whether that base instability is a benign reduction order or a latent race is a separate, older question.
- **B1.3 still reads FAIL under the pre-registered rule**, so "no submit" is correct by the rule. My recommendation: re-score B1.3 with a comparator that allows for this non-determinism (below), on the existing data plus more calls. The pass would not come from loosening a rule.

## Evidence (all from the .pt files)
- S8: s9on call 1 (1a170f) and s8doff call 1 (57f542) are one-off outputs that differ from their other 4 calls. Every stack10 call is identical. So the old bases flip too.
- S9: s10on eager 0 (40739c) and s10off graph 0 (653e4b) are one-offs. The other 19 stack10 calls equal the modal output c64ec3, which all 20 old calls produced. Those two one-offs are the whole "rel 2.1e-3 > 1e-6" FAIL: the bound came from zero noise over 5 old calls.
- Rare-flip rate over S8+S9: stack10 2/42 calls, old bases 2/40. Fisher p = 1.0.
- U9, S16, U16, S16F: almost every call of every side gives a different output hash, stack9 and s8d included. Router-row hashes also flip. U9 has an alternate row 59f3c9 (s10 2/21, old 0/20). S16F has an alternate row e44d5c (s10 5/21, old 2/20 from s9off 1 + s8d 1). Combined alternate-row rate: s10 7/42 vs old 2/40, Fisher p = 0.16, not significant. It's worth watching with more calls, but it doesn't support a stack10-specific change.
- Router rows change while the inputs are identical. So the non-determinism sits **upstream of or inside the router** (attention output or the router reduction), not only in the MoE combine. Hunch to verify, not a finding: a split-K or split-KV reduction whose order depends on the run (atomics). Two places to check are how the fp32 partials P from the dense _gemm_splitk (cand_stack10.py ~13647) are reduced, and the FA3 split-KV combine.
- Window A bitid 0684 (T1 O1-on 3.2e-4 vs noise 0) looks the same: when the small sample shows zero noise, the 10x-noise bound collapses to 1e-6.

## Memcheck "1 error"
- It is a CUDA API return code (cuFuncSetAttribute INVALID_VALUE) during Triton loadBinary for the `dense` _gemm_splitk launch (cand_stack10.py:13648). It is not a device memory error. The run continued to SAN DONE fail=0, so the error was returned and handled at module load.
- Locally, Triton 3.6 checks that call and raises. So on the box either the Triton version differs or the call is retried. A cheap way to decide: run the same san script on cand_stack9 under memcheck locally (dev/gpurun). If stack9 shows the same single API error, it predates stack10 and doesn't matter for B1.3.

## Proposed re-score (step 1 is desk only, no box time)
1. Pre-register this rule, then apply it to the existing .pt files. B passes when its distribution of output and router hashes can't be told apart from A's: the same modal outcome, and rare-outcome rates that don't differ under a two-sided Fisher test at alpha 0.01. Every alternate output must also pass the reference check. They already do: rel L2 5e-3 to 8e-3 against bounds of 0.12 to 0.15.
2. If the next box window has a free slot, rerun skew10 with K=30 eager calls per side instead of 5. That costs seconds per side.
3. Separately, as correctness hygiene for stack9/10: find the non-deterministic reduction (step 1 of the Opus investigation should show where it is) before batch invariance becomes a grader question. The graders check tolerance, not bit identity, so this is not a legality issue today.

None of this costs money. A box rerun goes to Yannic through T3 as usual.
