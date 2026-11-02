# Shared brief: the second, submit-grade review (final push)

You are the SECOND independent reviewer, from a different vendor than the first, of a file Team NotPellew intends to
SUBMIT to the Open Kernel Challenge (Muse Spark Open, H200 sm_90a). Repo: /home/yannic/Documents/Repos/MuseSparkKernelChallenge.
Wait on your own jobs; report only with results or when you need input. Time box: about 90 minutes.

## Context
- Yannic approved submitting compliant replacements that are at least as fast as the current board row
  (dev/research/FINAL_PUSH_20261102/STATUS_20261102_1333Z.md).
- A submit is public and the organizers read the top entries by hand, so this review is FULL: blockers AND
  should-fix items, rules, integrity, readability.
- The 2,000-replay H200 soak runs separately before the submit.

## Read
- The target, its builder notes, and the first reviewer's report (in the same directory).
- The problem's TASK.md "Rules" and the organizers' text at the top of AGENTS.md: no harness tampering, no caching,
  no work outside the timed call, precision, CUDA-graph rules, Apache-2.0, real speedups that can be upstreamed.
- The AGENTS.md team section: the HARD portability rule (FP32 router at T<=8, every SGLang BF16 boundary, one MoE
  layout, no N2/N2b) and the conservative precision reading.

## Check
1. Rules and integrity. Anything a manual reviewer could read as gaming the judge (timing-dependent behaviour beyond
   internal route choice, hidden or obfuscated code, data-dependent caching) is a BLOCKER.
2. Precision and portability, as above, on every reachable path for scored, test AND nearby shapes.
3. Correctness risks, including the async/replay paths the soak will exercise.
4. License and attribution for every borrowed piece (MIT/Apache headers, NOTICE).
5. Prepare and total time limits.

## Constraints
- Read-only, except your one output file. Compile-only checks via dev/gpurun's rules are allowed: one job at a time,
  MAX_JOBS=1, MemAvailable >= 10 GiB, OKC_SKIP_STALE_LOCK_CLEANUP=1. Never execute sm_90a code.
- No okc, no git, no box, no installs, no child agents.
- Never print secrets. Run `date -u` before writing times.

## Deliverable
`REVIEW2_<you>.md` next to the target, with:
- a verdict of CLEAN-TO-SUBMIT or BLOCKED;
- blockers with file:line and a fix;
- should-fix items;
- residual risks.

Reply with the verdict and the blockers.
