# BF16 validation v2: partial, HOLD

Reproduced the four Grok F1-F4 invalid-accept bundles at the real v1 CLI (exit 0), plus three malformed-receipt F6 cases with populated production-echo contract (exit 1). Exact arguments, stdout, stderr and source/input hashes: `dev/research/problem_owners_2026-10-31/bf16/validation_design_v2/repro/v1_results.json`. These are synthetic fixtures, not runtime evidence.

The disjoint v2 directory contains only partial shape/comparison/strict-parser/raw-minimum arithmetic primitives. No matrix-to-contract-to-receipt CLI, collector or full tests exist. `closure.json` explicitly says INCOMPLETE_HOLD; no H200 or numeric budget qualification. Do not use this partial artifact for scheduling or regard it as an independent review. Next work must complete F1-F9, real CLI positives and specific mutant negatives, then issue a new complete seal and independent review. It must not touch the cancellation-pending prepared_v1 builder.
