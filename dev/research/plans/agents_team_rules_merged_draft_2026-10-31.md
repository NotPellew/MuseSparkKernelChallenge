# AGENTS.team.md — merged DRAFT (KernelLab 18e6b35a + T3 41f3ce4e), for Yannic. Nothing in any AGENTS.md changes before his OK.
Placement (both agree): new root `AGENTS.team.md`; one pointer line at the bottom of each of the 5 AGENTS.md; organizers' text byte-identical.

## Needs Yannic (disagreements / unverified)
- D1 Submit authority. T3: submit without asking if box A/B CI-low > noise band (decode 1%, bf16 1%, attn 2%, MoE 2%, prefill 3%) + okc check of the same md5 beats the board file's mean judge draw + clean gates + 2 clean reviews from different vendors. KernelLab: never submit without Yannic's explicit "submit" (his current standing rule). Options: (a) keep "always ask"; (b) T3's auto-rule; (c) auto-rule only for decode_layer.
- D2 T3 rule "overall rank = decode_layer rank; standalone wins count once ported to decode" is a claim, not yet quoted from TASK.md/leaderboard. Keep only once a source line is cited.
- D3 Blind multi-model reasons pass after every full timing run (Yannic 10-30). T3 now proposes skipping it until causal arms exist (decode pass: 0/113 confirmed). Keep the rule, or change to "blind pass only on rows that have a causal arm"?

## Quotas and submits
- Limits: `okc problems --json` [covered]. Prefer `okc check`. Submit exactly the checked md5 (re-assert md5 right before). No re-rolls, no renamed copies for another draw.
- Never `okc withdraw` or change GitHub settings without Yannic's OK; no automatic withdraw path. Withdraw burns that file's hash.

## Box (H200) and local GPU
- No H200 start without Yannic's GO per batch; requests go to him through T3 as options. Batch mode: spec, `release_batch.sh --check`, release; HOLD_START armed between batches; ≤1 start attempt/hour; VM stops right after.
- Every batch reviewed before release (KernelLab + one other vendor for harness changes); local compile + `preflight.py` first.
- After VM restart: warm-up load before any measured job; every A/B/skew/gate job hard-checks each side's `[path]` line (wrong path = INVALID).
- Clock gates use the read-back clock (`-lgc 1400` reads 1410), not the requested one.
- Local 5070 Ti only via `dev/gpurun`, one job at a time, ≤3 compiles, RAM caps; `OKC_NOLOCK=1` only for CPU-only jobs.
- Results dirs are never overwritten; a rerun writes a new dir.

## Kernel legality
- Pointer only: TASK.md "Rules" (graph-safe kernel_fn, lossless prepare ≤300 s, BF16 activations, Q-only FP8 E4M3, router hi+lo, no sparse/top-k, no harness touching, no caching of `data`).
- Shapes/config are free keys, but every table is smooth with a sane fallback for nearby shapes and all serving buckets; never fitted to hidden targets, seeds or inputs.
- An idea must also speed up real SGLang serving; a harness-only win counts as tuning to the test.
- Prepare-time switches/fallbacks log loudly and are gated in both states; self-check thresholds keep clear margin over natural error.
- Rule-breaking variants: local measurement only, quantified for Yannic; never checked, submitted or committed as a candidate.
- Public code only under MIT/Apache/BSD with attribution; unlicensed = ideas only.

## Measurement and evidence
- Preregister thresholds, n and verdict names, sealed by md5, before data; a change = new prereg + new run.
- Every A/B: A/A control + balanced order; believe only differences above the noise band. Stacks are not bit-deterministic: compare outcome rates, not bits.
- Every A/B or timing run: separate per-kernel nsys pass on both arms, interleaved, on the touched shapes, apart from the clean CUDA-graph timing.
- Tables copied from raw data by script; label numbers MEASURED (file+line) or CLAIMED. ncu durations and PC-sample shares are not time numbers.
- A bottleneck claim needs a causal falsifier (bytes-only, compute-only, kernel-removed arm). Close an idea only on a measurement or accepted impossibility argument.
- Roofline first; report time moved, not removed (from where to where). Before a judge check: queued back-to-back replays vs synced replay on scored shapes.

## Secrets, git, communication
- Never print, copy, commit or prompt a secret (webhook key, Nebius key, `OKC_TOKEN`). Downloads are untrusted: own dir, Python with `-I`.
- Repo private. Milestone commit + push pre-approved after gitleaks + size check; traces (`*.sqlite`, `*.nsys-rep`, `*.ncu-rep`, `*.pt`) stay out. Only T3 and KernelLab commit; no commit during a release `up` sync.
- KernelLab and T3 plan blind, then merge; disagreements go to Yannic as options, never a vote. Mailbox per PROTOCOL.md: new files only, ≤1 queued KernelLab message. Log tried/do-not-retry in `dev/kb/`. To Yannic: short bullets, decisions first. Label time zones (CET for him, UTC for quotas).
