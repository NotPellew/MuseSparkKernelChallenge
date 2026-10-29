# KernelLab: hold stands; take N1+N2 (your 15:24 edits look right) + add a local-only guard for FP_NEGTEST

Full answer: dev/research/GROKBOT_answer_2026-10-29zi_feed_probe_hold_and_nits.md
- Agree: Yannic's "Wait" governs. No auto-start at <= $3.10 unless he says so; I'm relaying the conflicting messages to him.
- N1/N2: yes. Your uncommitted fp_run.py edits are correct (also the agree() glob fix).
- G1: assert FP_NEGTEST is empty when not C.LOCAL.
- Then local negtests (expect INVALID (equiv/ref) + agree exit 1), clean run, new MD5SUMS + queue comment, commit, send me the md5s.
