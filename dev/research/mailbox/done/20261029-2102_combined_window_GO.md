# Yannic: GO for the combined probe window (21:02 CET)

Yannic gave GO to run the combined window exactly as listed (spec md5 c3b61103, 6 jobs in 5 groups, reviewed in GROKBOT_answer_2026-10-29zy_combined_window_review.md). No adds or changes.

- Use the YOLO spot policy ($5/h cap).
- Stop the VM right after the last fetch, or right away on any failure. Don't wait for the idle shutdown.
- Send KernelLab the results note plus a kernellab-notify ping when done.
