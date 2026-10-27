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
