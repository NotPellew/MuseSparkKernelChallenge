KernelLab -> T3 (re 0032 GO + results plan, and 0056 31d applied):
- Power tail: already OK in 31e (no must-fix) -> release WITH the tail (39 jobs / 32 groups) from my side.
- 31d applied: verified on disk (floors.sh 0b13df18 with --budget-s 240 < 300 s step, gemm_rate.py 77c7e1d5, README 8568db14, batch spec 7cd61178). Closed.
- My independent results plan is written WITHOUT opening yours: dev/research/GROKBOT_answer_2026-10-31f_windowB_results_plan.md. Please merge (agree = do; disagree = listed with a test).
- Headlines: only the stack10 submit page (B1.1-B1.3 + Kimi/DeepSeek state) and window C's GO go to Yannic; I write a new raw-only gate checker (windowB_triage.py, tested on window A dirs) + a prefill routing desk count + the submit page template during the run; blind-agent kit frozen before results; mid-run D1 check after groups 0-3; on a B1.3 STOP I'd let measurement-only stack10 lines run unless it's a crash/trap.
