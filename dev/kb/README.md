# NotPellew Knowledge Base (KB)

Welcome to the team NotPellew Open Kernel Challenge knowledge base.

This KB preserves the experimental record, architectural findings, and operational context across ~10 agents and multiple model families (Claude Opus, Gemini, DeepSeek, Grok 4.7, Kimi K2.8, etc.) since 2026-10-23.

---

## 1. Directory & File Layout

- **Problem KBs (Kernel Boards & Workloads)**:
  - `dev/kb/attention_decode.md`: Gated attention decode (`muse_attention_decode`)
  - `dev/kb/bf16_proj.md`: Dense projections (`muse_bf16_proj`)
  - `dev/kb/prefill_layer.md`: Prefill layer (`muse_prefill_layer`)
  - `dev/kb/moe_w4a16.md`: Routed experts (`muse_moe_w4a16`, maintained by Grok agent)
  - `dev/kb/decode_layer.md`: Full decoder layer (`muse_decode_layer`, maintained by Grok agent)
- **Cross-Cutting Workstreams**:
  - `dev/kb/serving.md`: End-to-end serving constraints, SGLang integration, model weights, and port plan
  - `dev/kb/infra.md`: Judge mechanics, noise thresholds, hardware constraints, H200 rentals, and tooling runbooks
- **Agent Lane Context Snapshots**:
  - `dev/kb/agents/<lane>.md`: Deep contextual snapshots of completed or in-flight agent lanes (e.g., `opus_attention`, `grok_bf16`, `prefill_round`).

---

## 2. Verdict Vocabulary

Every idea, variant, or experiment measured or designed must use one of the standard verdicts in its TRIED ledger:

| Verdict | Definition |
|---|---|
| **ADOPTED** | Shipped into the active board submission or leading candidate line with verified speedup. |
| **REJECTED** | Measured structural loss exceeding the problem noise threshold. Must include evidence ID and reason. |
| **NEUTRAL** | Measured delta falls inside the noise band ($|\Delta| \le X\%$). Cannot be distinguished from judge node noise. |
| **REFUTED** | Core premise or theoretical hypothesis proven false mathematically, architecturally, or empirically. |
| **BLOCKED** | Legitimate approach that cannot run due to OKC rules (precision/caching/prepare limits), GPU budget, or missing hardware capabilities. |
| **DISPUTED** | Conflicting findings between models/verifiers or between lab and judge measurements, requiring resolution. |
| **UNTESTED** | Designed or verified theoretically, but not yet measured on hardware or judge checks. |

---

## 3. Update Protocol

All agents working on the NotPellew codebase MUST follow this protocol:

1. **Read First**:
   - Before proposing or writing code, read the **"Do not retry"** and **"REVISIT"** sections of the relevant problem KB file.
   - Do NOT propose or retry any idea listed under "Do not retry" without human approval.
2. **Append, Never Overwrite**:
   - Add dated rows to the TRIED ledger for every new check, lab benchmark, or H200 measurement.
   - Grok and documentation agents work in parallel: do not overwrite sections or files owned by other lanes.
3. **Evidence Requirement**:
   - Every claim, number, and status change MUST cite concrete evidence:
     - OKC Check Job ID (e.g. `9f588870fd924da1`)
     - H200 session log path (e.g. `h200/results/...`)
     - File and line number (e.g. `dev/research/NOISE_LEDGER_2026-10-27.md:145`)
   - Distinguish judge checks (noisy cross-node), paired in-process labs (isolated/trustworthy), H200 dev-box runs (distinct node), and local sm_120 runs (correctness only).
4. **Noise Discipline**:
   - Abide by the decision thresholds in `dev/kb/infra.md` (`NOISE_LEDGER_2026-10-27.md`):
     - `attention_decode`: $\Delta > 2.0\%$ (requires $N \ge 2$ checks)
     - `bf16_proj`: $\Delta > 1.0\%$ (requires $N \ge 2$ checks)
     - `prefill_layer`: $\Delta > 3.0\%$ (requires $N \ge 3$ checks)
     - `decode_layer`: $\Delta > 1.0\%$ (requires $N \ge 2$ checks)
     - `moe_w4a16`: $\Delta > 2.0\%$ (requires $N \ge 2$ checks)
   - Never swap board files or declare victory on sub-threshold margins.
5. **Rejection Standard** (Yannic, 2026-10-30):
   - An idea may be closed (REJECTED / REFUTED / do-not-retry) ONLY with (a) a measured result on the H200 or the judge, or (b) a technical impossibility argument that a second reviewer accepts: rules, hardware limits, or a byte or FLOP floor that the idea cannot beat even with zero overhead.
   - Another agent's prediction, a replay model, a cost estimate or a "probably slower" is NOT enough. Such an idea stays **UNTESTED**, with the estimate and its author recorded, and gets a cheap falsifier (a microbench or one box job) written next to it.
   - A failed *implementation* closes only that implementation, not the direction. Write "variant X lost", never "fusion / compression / sync is a dead end".
   - Higher issue activity, occupancy or utilisation is not evidence of speed: only time is.

## 4. Filled 2026-10-27 ~21:20 UTC (Grok, MoE + decode only)

`dev/kb/moe_w4a16.md` and `dev/kb/decode_layer.md` are the ledgers for those two problems. Live rows that hour: MoE `9578a411f18646a5` at 1.93× (rank 244); decode `3ae6567800da43a0` at 1.8253× (rank 172). `h200/BOARD.json` still pins decode to o10k. Trust the leaderboard job, then the KB.

Lane snapshots under `dev/kb/agents/`:

- Finished MoE: `moe-r17-dfl.md`, `moe-r18-l13.md`, `moe-r19-mkw.md`, `moe-r20-wsk.md`.
- Finished decode: `decode-o9-admit.md`, `decode-o10-c1.md`, `decode-o11a.md`, `decode-o12.md`.
- In flight, not a final handoff: `moe-r21-fsk.md`, `moe-r21k-zgc.md`. Do not edit `problems/moe_w4a16/r21/` or `r21k/`.

Git history does not contain this work. The record is the Markdown. Append a dated TRIED row when a new check lands. Do not overwrite these files.


## Public code policy (Yannic, 2026-10-27 21:21 UTC)
- Code from public repos may be adapted **only if the repo's LICENSE permits it** (MIT / Apache-2.0 / BSD). Unlicensed or restrictive repos: read for ideas only, copy nothing.
- Attribute every reuse in the file header and in NOTES / this KB: repo, commit, license, what was taken.
- Reused code passes the same gates as our own: two independent reviews, sync rules (fence.proxy.async, PDL, cooperative launch for in-grid waits), soak, nearby shapes, prepare budget.
- Never reuse anything that games the judge (output caching, work outside the timed call, lower precision). Serving patches are Apache-2.0, so reused code there must be Apache-compatible.
