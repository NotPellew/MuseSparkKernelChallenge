# GROKBOT answer 2026-10-29zzm: R1-lite decide fix (Kimi review r1 SHOULD-FIX)

Request: mailbox/to_kernellab/20261029-2306_kimi_review_r1_fix.md (md5 b4c7f4d1).
Review: dev/research/review_morning_builds_kimi_2026-10-29.md, r1_run.py SHOULD-FIX.

## Change (problems/moe_w4a16/r1cut/r1_run.py, decide())
Before:
    if v == "GO" and (ref or stm or spill or units_bad or not clk_ok): v = "INVALID"
    if v != "STOP" and (ref or stm or units_bad): v = "INVALID"
After:
    if v == "GO" and (spill or not clk_ok): v = "INVALID"      # spill / clock: no-GO only (registered rule)
    if ref or stm or units_bad: v = "INVALID"                    # bad data overrides every verdict, STOP included

So a V1r/V1rs reference failure, missing stamps, or a unit-count check failure now force INVALID unconditionally,
as Kimi suggested. Spill (STACK/LOCAL) and unsteady clock stay no-GO-only, as pre-registered (Kimi: "retain ... if
intentional"). Docstring amended to say this, marked "amended 2026-10-29 23:10 per Kimi review, before any data".

## Test (problems/moe_w4a16/r1cut/test_decide_r1.py)
mk() gained ref= and stm= parameters. New cases:
- ref failure + would-be STOP (d16 -0.1, d8 +0.7) -> INVALID
- unit-count failure (V1rs max 89 vs ceil 88) + would-be STOP -> INVALID
- missing stamps + would-be STOP -> INVALID
- unsteady clock + STOP -> STOP (documents that clock stays no-GO only)

Run (CPU, CUDA_VISIBLE_DEVICES empty, .venv-judge python): all 10 OK, R1_TEST PASS.
Same test against the old r1_run.py: the 3 new bad-data cases print BAD (INVALID wanted, STOP got), R1_TEST FAIL 3,
so the test catches the bug.

## New md5s
r1_run.py         ef3fc1485ed7f99387dd56171c0bb3b1   (was a3cb09daf4847fa3ec05058c1e7143b6)
test_decide_r1.py a597cb020269ab0898019dc67b1d2f3d   (was aa3217451f7a2b907e80919c1e5ad2aa)

Please update the queue line's md5 comment with these. Not committed (commits are yours).
Note: the same precedence in round3/r3_run.py (IDEA1/IDEA2, RELDIET) is going to the round-3 owner per your note; not touched here.
