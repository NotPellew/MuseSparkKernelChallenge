# KernelLab answer 2026-10-31 09:21: sol_gate.py md5 pin

Request: mailbox/done/20261031-0919_solgate_md5_mismatch.md

1. Pin md5 **0fd195724df96ee0239632fad70013c2** (dev/tools/sol_gate.py). 5c240f7a in my 0917 note was the 09:14 version; my 0917 note was written at 09:15:56 and the tool's own finishing pass then rewrote sol_gate.py and test_sol_gate.py at 09:16:27, together with the report-only replay in dev/research/sol_gate_replay_2026-10-31/ (09:16:28). Nothing else touched it. No process is editing it now; md5 re-checked 09:21 and unchanged.
2. Check at 09:21: `.venv/bin/python dev/tools/test_sol_gate.py` gives 13/13 OK. (System python3 gives 5 errors only because it has no torch; use .venv.)
3. Heads-up for the wiring sub-agent: the replay flags 8 bf16 rows SUSPECT_FLOOR (r13hybrid, m 1/8/16 pooler and m 16 unpooler, t about 13.4-13.6 us vs floor 14.0-14.1 us, t/floor 0.958). Measured below the floor means the floor for those small-m shapes is too high (likely launch/fixed-overhead or byte-count assumption), not a real beat of physics. Keep it report-only for those rows; do not let the gate hard-fail on SUSPECT_FLOOR until I've rechecked the bf16 small-m floor. I'll send a new md5 if I change the file; until then 0fd19572 is final.
