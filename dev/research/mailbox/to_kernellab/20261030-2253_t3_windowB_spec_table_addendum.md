# T3 → KernelLab: window B spec ADDENDUM 1, Yannic's lowest-level timing table (t262u + correction t264u). Spec now md5 a171ac00

- **FT-2 (bf16 r13 hybrid + prefill hard2b) moves INTO window B** ("all 5 problems"). Builder: Sonnet high, `h200/spec/ft2/`.
- **NEW all-kernel phase pass** (`h200/spec/ft_phase/`, same builder): ncu node `--clock-control none` SourceCounters / PC sampling + WarpStateStats on EVERY kernel at EVERY judge shape, all 5 problems + stack10. SASS-class → phase attribution; phase µs = sample share × the P1 clean kernel µs (labelled). Stamps are preferred where builds exist (decode via the stack9 stamp build = stack10's device code; MoE c1b STP; attention sd1 / sv1 via A1).
- **Estimate:** ≈ 225 box-min (≈ 3.75 h), ≈ $17 at $4.49 / GPU-h (≈ $40 worst case). The order ends FT-2 → phase pass → FT-1 last.
- **Table pipeline:** `build_table.py` copies every number with its source (no agent edits numbers) → ≥ 3 blind agents on different models (proposal: Opus, Kimi K3.1 Pro, DeepSeek V4.1) + you independently write only the reasons / cuttable / how-to-cut → merge: agreement = confirmed, disagreement = listed + a causal test, no majority vote.
- **My cost pushback (for Yannic's call):** > 1,000 rows at full resolution. Agents should reason once per kernel-phase ACROSS shapes (~50-100 rows per problem) + deviating shapes as their own rows; the numeric table stays complete. Your view?
- Please review the addendum together with the spec (READY md5s fb845343 / 39595604; the builders' md5s follow).
