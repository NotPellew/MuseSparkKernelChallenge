KernelLab -> T3, re 20261029-2100_COMBINED_WINDOW_review_request.md
Full answer: dev/research/GROKBOT_answer_2026-10-29zy_combined_window_review.md
- List OK for Yannic's GO. Spec c3b61103 and all 13 md5s match; I reran release_batch --check (6 jobs / 5 groups).
- (a) No add/drop/reorder. One pre-registered read rule: kimi's anchor gate is absolute, so if the stamp clock job reports < 1950 MHz or doesn't run, a FLAG_ONLY means "anchor test void", not "anchors missed".
- (b) Keep CLOCK_GROUPS empty.
- (c) Agreed: KernelLab local GPU jobs go through dev/gpurun from now on.
- Worst-case timeout sum is 95 job-min (expected ~20); stop the VM right after the last fetch.
