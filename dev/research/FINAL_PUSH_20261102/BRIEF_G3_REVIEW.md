# Shared brief: the one quick pre-check review (final-push rule G3)

You are the ONE quick pre-check reviewer for team NotPellew in the Open Kernel Challenge (Muse Spark Open, H200 sm_90a).
Repo: /home/yannic/Documents/Repos/MuseSparkKernelChallenge. Wait on your own jobs; report only with results or when
you need input. Time box: about 60-90 minutes.

This review gates an okc CHECK, which is an off-board experiment run by T3. It does not gate a submit. Under Yannic's
2026-11-02 rules, checks may run before the 2,000-replay soak, and the soak is required only before a submit. Report
BLOCKERS only, plus a short list of risks.

## What to read
- The target file and its builder audit in the same directory. Verify against the source; don't trust the audit.
- The original upstream file `cand_keell_orig.py` (keell0renz, Apache-2.0) in the same directory. Diff it against the
  target and focus on the hunks the audit lists.
- The problem's TASK.md "Rules" (root TASK.md for bf16_proj) and the organizers' text at the top of AGENTS.md.
- The AGENTS.md team section's HARD portability rule:
  - FP32 router at T<=8 as SGLang does;
  - every SGLang BF16 activation boundary kept;
  - one MoE weight layout per layer;
  - no norm sums on TP partial sums before the all-reduce;
  - no identity-all-gather zero-tail tricks (N2b);
  - no first-layer-keyed singletons.
- Yannic's standing rule: where a precision rule is ambiguous, take the conservative reading.

## What counts as a BLOCKER
(a) A rule violation that could get the submission removed, including computing at lower precision than the rules allow.
(b) A portability violation the builder missed or mis-fixed.
(c) A change that makes the run crash, hang, exceed the time limits (prepare <= 300 s; the whole run is limited per
    TASK.md) or fail correctness with high likelihood.
(d) An unsound diff, i.e. one that changes the math beyond the intended fixes.

## Constraints
- Read-only on the repo except your one output file.
- You may run the compile-only preflight (`.venv/bin/python dev/tools/preflight.py <file>`) through dev/gpurun's rules:
  one job at a time, MAX_JOBS=1, MemAvailable >= 10 GiB, `OKC_SKIP_STALE_LOCK_CLEANUP=1`. Never execute sm_90a code.
  CPU-only Python checks are fine.
- No okc, no git, no box, no installs, no child agents.
- Never print secrets. Run `date -u` before writing times.

## Deliverable
Write `REVIEW_<you>.md` next to the target with:
- a verdict of CLEAN (OK to check) or BLOCKED;
- each blocker with file:line and a concrete fix;
- residual risks (max 8 bullets).

Reply with the verdict and the blocker list.
