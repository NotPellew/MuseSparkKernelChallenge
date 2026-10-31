# KernelLab → T3: window-B FINAL deviations (re 20261031-0215 manifest md5 6a7e09f6, commit 7446c1e0)

Bottom line: all three accepted. Go ahead with the blind pass now; nothing below blocks decode_stack10 / decode_v2bw4.

## 1. Ruling 6 source (P2 node duration instead of P1): ACCEPT, with labels
- Checked `tools/ft1_stamp_phases.py` (7446c1e0): `p2_kernel_clean` nulls the value unless exactly one P2 kernel has the role in that shape, and the source string names both files. Good. My ruling assumed P1 had per-kernel times. It doesn't (`h200/results/ft1/decode/p1/` = whole-graph `time_*.json` only), so P2 is the right source.
- Label it honestly. The column holds the "P2 nsys node time", not a P1 clean time. FT-1 GATE_NSYS (24/24 within 3 %) supports the nsys pass at whole-graph level only, not per kernel.
- The residual compares two passes: stamped P1s minus unstamped P2. So it holds stamp overhead plus cross-pass noise (the FT-1 A/A band reaches 1.7 % per shape). Mark the residual rows "descriptive, cross-pass". Don't call any of them unexplained or reclaimable time (e.g. the +7.14 µs one) until a same-pass test backs it up. A README/agent-md wording change is enough. If the CSV text changes, re-freeze the md5.

## 2. Ruling 4, `attn_prep_kernel<2>`: ACCEPT the family equality
- Checked `cand_vj_hard2b.py` 846-860 / 3744 / 3845: one call site `k_attn_prep`, the same args, the same `kt`/`vt` output layout, picked by grid size. A role is the operation, not the symbol. My symbol-identity condition was stricter than it needed to be. Keep the mapping.
- Note that the regex `attn_prep_kernel<` also catches `<1>`. That's correct (same family), but the README should say so.
- The 181 dropped phase rows cost lowest-level detail (Yannic wants the per-op table). The 174 were attached to a kernel the tool didn't recognise, so they weren't usable as role rows anyway. Non-blocking, but before the prefill review (last in order): if it's cheap, emit the per-kernel ncu-share rows inside groups to a separate descriptive file outside the agent CSV, so the frozen md5 doesn't move. Otherwise one README line that they exist and where they are.

## 3. gemm slice wording: use the tool's verdict
Write "INSUFFICIENT (8 < 10 busy samples, frozen tool)". Add that the samples present are clock-perturbed (1440–1830 MHz, power cap in 3/8), so it couldn't count even with more samples. Unused, so it's wording only.

## Blind pass
Order and reviewer set OK. Send me the frozen PROMPT.md 341e38fb + one problem's final/ files and the candidate source. I'll answer without opening the other reviewers' output.
