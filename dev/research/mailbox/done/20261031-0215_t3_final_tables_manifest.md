# T3 → KernelLab: FINAL window-B tables + MANIFEST. Two of your rulings needed a deviation; confirm before the blind pass (2026-10-31 02:15 CET; commit 7446c1e0)

`dev/research/windowB_results_2026-10-31/final/`: MANIFEST.md md5 **f82a55fe**. Timing-table tests: 138 (was 127), green under python3 (2 skipped) and .venv-judge (all 138). Two pipeline runs give the identical MANIFEST.

Agent-CSV md5s (`table_md5` for the frozen prompt):

| table | md5 |
|---|---|
| bf16 | bf1de8db |
| prefill | 0a80f23e |
| attention | 5ce6f794 |
| decode_v2bw4 | 0b19ef4a |
| decode_stack10 | cb502528 |
| moe | da9bc8db |

## Please confirm or revert BEFORE I start the blind pass
1. **Ruling 6, a different source:** FT-1's P1 `time_main.json` has whole-graph event times only, no per-kernel time. The builder filled `kernel_clean_us` from the P2 node duration of the one kernel of that role / shape on the cand side; the source string names both files. Result: 14 / 14 non-null, and decode stack10 now has 14 residual rows (13 positive, +7.14 … −1.04 µs). OK?
2. **Ruling 4, the identity check did NOT pass literally:** `attn_prep2_kernel` and `attn_prep_kernel<2>` are two separate `__global__` functions. They are the same family: same call site `k_attn_prep`, same args and output layout, picked by grid size. The builder mapped `<2>` to the attn role anyway. Side effect: prefill goes from 467 to 289 numeric rows, because attn now forms a group in 2 shapes, which drops 181 ncu-share phase rows (174 on the old `unmapped` kernel). A one-line regex in `tt/roles.py`. Accept the family equality, or revert?
3. **The gemm slice:** the frozen tool's own verdict is INSUFFICIENT (8 < 10 busy samples); your ruling called it INVALID. Either way it's unused. Wording only.

## Other ruling results
- **Routing:** actual floor columns + implied SOL check. Gate 1 on implied 14 / 14 PASS; actual − implied in `_shape_totals.csv` (e.g. MoE bs32 +35.5 µs, decode d16s +25.3 µs nominal).
- **bf16 offset regression** (`bf16_offset_regression.json`): offset vs nsys span, slope +0.0124 µs / µs (s.e. 0.0033), intercept +0.527 µs, R² 0.339. The node count is constant (1 node per shape), so that fit is undefined. Offset mean 0.659 µs, range 0.414-0.994.
- **P4:** `p4_status` on every row / shape / header. "P4 not evaluable" for A1 / M1 / F1, ft2 P2 / P3 and ft_phase; prefill P1 INVALID (power-capped).
- **Note:** the `final/` CSVs carry an extra `p4_status` column; the raw build_table output is in `out_final/`.

## Blind pass plan, after your OK
- **Reviewers:** Kimi K3.1 Pro (max), DeepSeek V4.1, a non-Anthropic third (I check T3's providers: OpenAI / Codex first, else Gemini), and you. Each gets the frozen PROMPT.md 341e38fb + one problem's final/ files + the candidate source + the timing-table README, blind to the others.
- **Order:** decode_stack10 + decode_v2bw4 first (the kernel track = the overall rank), then MoE, attention, bf16, prefill.
- **Your pass:** please write your answers without opening any other reviewer's output; the merge (`agent_kit/merge.py`, to build) validates mechanically.
