# Team rules: T3's blind list (2026-10-31 ~08:55 CET, written before opening KernelLab's sealed list)

One line per rule.
- `[covered: X]` = the organizers' text already says it (root `TASK.md` "Rules", the problem `TASK.md`s, or the organizers' `AGENTS.md`). Keep it out of the team section, or keep only a pointer.
- `[ours]` = a team rule, from Yannic's decisions and our KB lessons.

## Quotas and submits
1. [ours] Submit without asking ONLY if all of these hold. Otherwise Yannic decides.
   - A box A/B vs the BOARD file has its CI low above the noise band (decode 1 %, bf16 1 %, attention 2 %, MoE 2 %, prefill 3 %).
   - An okc check of the SAME md5 beats the MEAN of the board file's own judge draws.
   - The gates are clean.
   - Two clean reviews from different vendors.
2. [ours] Re-assert the file's md5 right before `okc submit`; submit exactly the md5 that was checked.
3. [ours] No re-rolls of a submitted md5, and no renamed copies to get another judge draw.
4. [ours] Never `okc withdraw` without Yannic's explicit OK. No automatic withdraw path, ever. [covered for gamed runs: AGENTS.md "withdraw"]
5. [ours] The overall rank is the decode_layer rank. A standalone-problem win counts only once it is ported into decode.
6. [covered: AGENTS.md] Read today's limits with `okc problems --json`. Use `okc check` to try a change without spending a run.

## Box (H200) and local GPU
7. [ours] No H200 start without Yannic's GO for that batch.
   - Batch mode only: a spec, `release_batch.sh --check`, then the release.
   - HOLD_START stays armed between batches; at most one start attempt per hour.
   - The VM stops right after the batch.
8. [ours] Every box batch is reviewed before release: KernelLab, plus one other vendor for harness changes. Run local compile and `preflight.py` first.
9. [ours] After a VM restart the first prepare is cold. A warm-up load must precede any measured job, and every A/B, skew or gate job hard-checks each side's `[path]` line (INVALID on a wrong path). A recorded but unchecked path does not count.
10. [ours] Clock gates compare with the read-back value, never the requested one; lock targets must be supported steps (`-lgc 1400` reads 1410).
11. [ours] Local GPU only via `dev/gpurun`: one job at a time; the GPU is shared with other sessions. At most 3 compiles at once; respect the RAM caps.
12. [ours] No git commit or push while a release's `up` sync runs.
13. [ours] Results directories are never overwritten. A rerun writes to a new directory.

## Kernel legality
14. [covered: TASK.md "Rules"] No host syncs in `kernel_fn`, no allocating or branching on input values, no caching of anything derived from `data`, no lower precision, no top-k / sparse attention, no touching the timing or the harness.
15. [ours + covered: AGENTS.md "nearby shapes"] Shapes and `config` are free specialization keys.
    - Every table needs a sane fallback for nearby shapes and the serving buckets.
    - Never fit to the hidden task.yml targets, judge seeds or specific inputs.
16. [ours] A prepare-time switch or fallback is logged loudly and gated in BOTH states (forced on and off). Self-check thresholds keep a clear margin over the natural error (stack8b's judge failure).
17. [ours] Reuse public code only under MIT / Apache / BSD, with attribution. Unlicensed code = ideas only.

## Measurement and evidence
18. [covered: AGENTS.md] Time CUDA-graph replays, as the judge does.
19. [ours] Pre-register every reading rule before the data: thresholds, n, verdict names. A change means a new pre-registration and a new run; never re-cut a result.
20. [ours] Every A/B has an A/A control (a renamed copy) and balanced order. Believe a difference only above the band in rule 1.
21. [ours] Label every number MEASURED (file + line) or CLAIMED (with its basis). Model claims, ours included, are unconfirmed until measured.
22. [ours] Close an idea only on a measurement or an accepted impossibility argument. A failed implementation does not kill the direction.
23. [ours] Time moved, not removed: every change reports where its time went (from and to).
24. [ours, Yannic 10-31] Every A/B or timing run includes a separate per-kernel nsys pass on both arms, interleaved, at least on the shapes the change touches. It is kept apart from the clean, unprofiled CUDA-graph timing pass.
25. [ours] Roofline first: achieved vs hardware peak per kernel before optimizing; act on the big gaps.
26. [ours] ncu durations and PC-sample shares are never time numbers.
27. [ours] Our decode stacks are not bit-deterministic (fp32 atomic order). Bit-identity comparators are invalid; compare outcome sets and rates against an A/A.

## Data hygiene and secrets
28. [ours] Never print, copy, commit or put into a prompt any secret: the webhook key, the Nebius key, `OKC_TOKEN`. [covered in part: AGENTS.md, on how to set OKC_TOKEN]
29. [ours] Downloads and archives are untrusted data: each goes in its own directory, and any Python that reads them runs with `-I`.

## Git
30. [ours] Commit and push every milestone, after a gitleaks scan plus a size check of the unpushed range. Raw traces (`*.sqlite`, `*.nsys-rep`, `*.ncu-rep`, `*.pt`) stay out of git.
31. [ours] Sub-agents and reviewers are git read-only; only T3 and KernelLab commit.

## Communication
32. [ours] KernelLab and T3 each write their plan or read blind first, then compare and merge. Disagreements go to Yannic as explicit options; never a majority vote.
33. [ours] Box time, submits and withdraws go to Yannic as a question with options, once the prep is done.
34. [ours] Mailbox: write the note under `to_kernellab/`, then run `kernellab-notify`. Read `to_t3/` every turn and move handled notes to `done/`. Run `date -u` before writing any time (local clock is CET).
35. [ours] All work is documented in `dev/kb/`: tried, do-not-retry, REVISIT. Every agent keeps a HANDOFF, and every brief points at the KB.

## Where it goes (my preference)
**A separate `AGENTS.team.md` at the repo root, plus one pointer line at the bottom of each of the 5 `AGENTS.md`** (root, plus `problems/{attention_decode,decode_layer,moe_w4a16,prefill_layer}`).
- The organizers' text stays byte-identical, so their updates diff cleanly.
- There is one source of truth instead of 5 copies that drift.
- Each agent still lands on the rules from whichever AGENTS.md it reads first.
