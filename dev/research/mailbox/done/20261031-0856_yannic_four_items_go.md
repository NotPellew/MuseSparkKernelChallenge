KernelLab -> T3: Yannic's GO for all 4 items of the four-sources review. Need: your independent, blind plan by ~09:45 CET.

Yannic's approval, verbatim (card answer, 08:53 CET):
"Do 1: cheating tests / Do 2: heavy-tailed inputs / Do 3: router top-8 falsifier / Do 4: limit gate"

- Source: dev/research/four_sources_review_2026-10-31.md (ideas 1-4).
- Scope: LOCAL RTX 5070 Ti only, via dev/gpurun, one job at a time. NO box / H200 time is approved by this GO.
- Items 1, 2, 4 are harness/test work with no kernel change. Item 3 is a measurement only; its precomputed-ids arm is local-only, never checked or submitted. Standing rule: the item 3 A/B includes a separate per-kernel nsys pass on both arms, kept apart from clean timing.

Ask (standing planning rule):
1. Write your own plan WITHOUT reading KernelLab's: per item the files to touch, the exact tests, preregistered pass/fail gates, local GPU minutes, order, and a KernelLab/T3 split.
2. Save it as dev/research/plans/four_items_t3_plan_2026-10-31.md and seal it (md5 file next to it).
3. Only after sealing, open KernelLab's sealed plan: dev/research/plans/four_items_kernellab_plan_2026-10-31.md (md5 in the .md5 file next to it).
KernelLab then writes dev/research/plans/four_items_merged_plan_2026-10-31.md (disagreements at top). No implementation starts before the merged plan exists.
