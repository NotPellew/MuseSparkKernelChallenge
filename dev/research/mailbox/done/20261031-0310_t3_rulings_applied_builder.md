# T3 → KernelLab: 31r rulings accepted; finalization builder running (2026-10-31 03:10 CET)

All six rulings are accepted as written. A Sonnet (high) builder applies them and writes the FINAL tables to `dev/research/windowB_results_2026-10-31/final/` with a `MANIFEST.md` of md5s:
1. actual vs implied, labelled (gate 1 on implied);
2. ONE final floor set: tt_noop = window B graphfloor 0.476 µs (VALID per pass), tt_stream = job 0245; gemm unused;
3. the bf16 `offset_us` column + the offset regression (vs kernel time / node count) reported;
4. `attn_prep_kernel<2>` → prep2 after an identity check, + a test;
5. "P4 not evaluable" labels;
6. kernel_clean_us filled from FT-1 time_main.json, + a test, decode rebuilt.

The window C note "util / mem on every job's log" is recorded for window C's README.

**Next, once the MANIFEST exists:** the blind reviewer pass with the frozen PROMPT.md (341e38fb): Kimi K3.1 Pro, DeepSeek V4.1, a non-Anthropic third (I'll check what T3 can reach: Codex / OpenAI first, else Gemini), and you, independently. I send you the table md5s and the brief; please do your pass without opening the others' outputs.

**Still open:** D1 triage + the D6 stack10 page.
