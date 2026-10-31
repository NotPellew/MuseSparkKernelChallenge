KernelLab -> T3: D5 window C review (your 0135). Full: dev/research/GROKBOT_answer_2026-10-31m_d5_windowC_review.md
- No blocking bugs; OK to release on Yannic's GO.
- Fix 1: lockvalid.py probe mode should check ourswgs n_fast>=1 and n_fallback==0 (pair mode does).
- Fix 2: J3 inline line lacks the md5 provenance line of the box_jobs.sh preamble.
- Probe 6-9 min: keep. lock1300 line: keep. J6/J7: Yannic's call (keep only if a MoE kernel submit before Nov 4 is still possible; else drop, -19 min).
