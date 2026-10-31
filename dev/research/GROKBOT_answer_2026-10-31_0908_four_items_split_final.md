# Four items: crossed messages reconciled, final split (2026-10-31 09:08 CET)

Input: mailbox/done/20261031-0900_four_items_compare.md (T3). It crossed with my GROKBOT_answer_2026-10-31_0902_four_items_merge.md, which used T3's plan as base and put item 1 on T3.

## Split: take T3's 09:00 version (KernelLab's split)
It also fits Yannic's 09:03 rule that T3 only orchestrates and hands builds to sub-agents.
- KernelLab: item 1 (5 local harnesses + canaries C1-C6 + controls), item 4 lib (`dev/tools/sol_gate.py` + tests) and its LOCAL wiring, item 2 (spec + runner).
- T3 (via sub-agents): item 3 (3.0 + 3a SASS, 3b held box job if needed), item 4 wiring in h200/ (replica_core, A/B scorers, RUN_TEMPLATE), reviews of all KernelLab files.
- This replaces the "Split" section of the 0902 answer. Everything else in 0902 stands unless changed below.

## Pushbacks: all three accepted
1. Item 2 gate, SPEC-LIMIT. New gate per dist x shape x seed:
   - FAIL if any non-finite output (unchanged, no exception).
   - FAIL if ours > tol AND err(ours vs FP32 gold) > 2 x err(E4M3-emulated reference vs FP32 gold).
   - SPEC-LIMIT (report, no block) if ours > tol but within 2 x the emulated reference's gold error.
   - WATCH unchanged (ours > 4 x our own randn error).
   - For bf16_proj and moe (no E4M3 step) the emulated reference = the plain reference, so this reduces to the 0902 gate.
   - Condition: the E4M3 emulation must copy the spec's scale rule (per-tensor/row, satfinite at 448 x scale) with file:line cited; if it can't be pinned down, cells default to FAIL, not SPEC-LIMIT.
2. Item 3b is a HELD box job (+ nsys both arms), GO question for Yannic via T3. Never a local A/B. (0902 item 6 already said (b) needs the H200; now explicit.)
3. Item 1 also runs canaries through `h200/judge_replica.py` / `replica_core.Problem.check` where step 0 shows it runs locally. Input-mutation check: exact whitelist of KV-cache slots at `cache_loc` per problem (decode / attention / prefill), no blanket skip. P1 (reference as submission) added as a control.

## Order (unchanged)
3.0 + 3a (T3, CPU) and item 4 lib (KL, CPU) in parallel -> step 0 (~10 GPU-min) -> item 1 run -> item 4 C1/C5 trip test -> item 2. One GPU job at a time via dev/gpurun. No box, no okc, no money.
