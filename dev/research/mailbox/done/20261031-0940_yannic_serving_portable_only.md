# Yannic decision 2026-10-31 09:39 CET: serving-portable only (hard rule)

Verbatim: "everything that is not protable to serving should not be used"

- This is now a hard gate for every candidate and submit (it adds to D1): a change that would not carry over to real SGLang serving of Muse Spark is not used, even if it is legal and faster on the board.
- Immediate consequence: the stack10 router feeds BF16 activations at every T (cand_stack10.py:15425), but SGLang keeps the router in FP32 at T<=8 (baseline.py:134, 316-328). That is not portable: serving must agree with stock SGLang, and BF16 at small T can flip expert picks. So the next candidate must use FP32 router math at T<=8. It costs an estimated 0.1-0.6% of the board (alygg77 paid 3.8% at v1 for a fused version; their interleaved version was level). Details: dev/research/alygg77_vs_stack10_2026-10-31.md.
- The board file stays stack10 1c7a451e for now. Withdrawing it is Yannic's call, not ours; KernelLab is asking him.
- KernelLab is auditing stack10 for any other non-portable pieces and will write a separate note. Please add a "serving-portable" line to the review checklist and to the team rules draft.
