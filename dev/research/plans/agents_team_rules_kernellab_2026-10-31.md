# Team rules — KernelLab independent list (2026-10-31, sealed before reading any T3 list)

Scope: a short "Team rules" addition for the repo's AGENTS.md files (root bf16_proj + problems/{attention_decode,decode_layer,moe_w4a16,prefill_layer}/AGENTS.md).
Organizers' text stays untouched. KernelLab preference: ONE file AGENTS.team.md at the repo root, plus a one-line pointer at the bottom of each of the 5 AGENTS.md (one source, no 5-way drift).
Tag [TASK] = already stated in TASK.md / organizers' AGENTS.md: keep it as a pointer only, do not restate it.

## Quotas and submits
- 10 submits + 20 checks per problem per day, reset 00:00 UTC; `okc problems --json` is the live source. [TASK: limits exist + reset; numbers are ours]
- Prefer `okc check`. Never `okc submit` unless an `okc check` of the SAME md5 passed and showed the gain, and Yannic said submit.
- Never `okc withdraw` and never change GitHub settings without Yannic's OK; auto-withdraw stays off. Withdraw is permanent and burns that exact file (hash dedupe).

## Box and GPU access
- H200 box time only through T3, and only with Yannic's GO; KernelLab never asks Yannic for a box GO itself.
- Local RTX 5070 Ti only through `dev/gpurun` (GPU flock + shared Thalvi lock + RAM cap), one job at a time; `OKC_NOLOCK=1` only for CPU-only jobs.

## Kernel legality
- CUDA-graph capturable: no `.item()`, `.cpu()`, syncs, allocation or branching on input values in kernel_fn. [TASK]
- prepare() may only repack / losslessly compress weights; ≤300 s incl. worst-case late-failure path; no JIT of third-party kernels inside prepare. [TASK: lossless + 300 s]
- Activations BF16; KV cache FP8; only Q may be cast to FP8 E4M3. Router: FP32 → BF16 hi+lo with FP32 accumulate is allowed. [TASK: router hi+lo, BF16 activations; KV/Q rule is per-problem TASK.md]
- No sparse / top-k attention, no harness gaming, no work outside the timed calls, no caching of anything derived from `data`. [TASK: gaming + fresh inputs]
- Tuning must be smooth across nearby shapes, never fitted to the hidden routing / scored draw. [TASK: nearby-shape review]
- An idea must also help real SGLang serving, not just the harness.
- Rule-breaking variants are local measurements only: never okc check, never submit, never committed as a candidate.

## Measurement and evidence
- Preregister pass/fail gates and seal them by md5 before any data exists; no rule changes after the fact (a new rule = a new sealed prereg).
- A bottleneck claim needs a causal falsifier that could prove it wrong (bytes-only, compute-only, barrier/kernel removed), not just stall reasons or bandwidth.
- Timing tables are copied from raw data by script, never by hand.
- Profiler passes (nsys/ncu/sanitizers) run separately from clean timing; clock validity is checked per job.
- Every A/B or timing run includes a separate per-kernel nsys pass on BOTH arms, interleaved, at least on the changed shapes.
- Report wait-time shifts: when time only moves from one part to another, say where it went.
- Full timing runs: lowest-level per-operation table; reasons/cuttability cross-checked by ≥3 blind sub-agents on different models plus KernelLab.
- Before a judge check: queued back-to-back graph replays vs a synced replay on the scored shapes (Guild t/42 gate).

## Data hygiene and secrets
- Never print, copy, commit or quote ~/.config/kernellab/webhook.env or its key; `kernellab-notify` sends pointers only.
- Large profiler artifacts stay out of git (.gitignore covers *.nsys-rep, *.ncu-rep, cubins, .env).

## Git
- Repo NotPellew/MuseSparkKernelChallenge is PRIVATE. Milestone commits + pushes are pre-approved after a secrets scan; anything else in GitHub needs Yannic's OK.
- No commits during the window-C/box sync (~3 min).

## Communication and coordination
- KernelLab ↔ T3 only via dev/research/mailbox (PROTOCOL.md): new files only, never overwrite; GROKBOT_answer files take the next free letter (check first, parallel runs write too).
- At most ONE queued KernelLab message in the T3 thread; check t3_queue before every send.
- KernelLab and T3 plan independently first, then compare and merge (same for research: blind sub-agents).
- To Yannic: short bullets, decisions and open questions first; push back when something is done the hard way.
- Times: CET for Yannic, UTC for quotas/judge; always label the zone.
