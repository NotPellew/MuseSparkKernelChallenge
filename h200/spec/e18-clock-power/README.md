# E18 — clocks and power while replaying the decode graph (judge duty vs hot loop)

**Hypothesis.** The judge's replay duty (~26 %: 256 MB flush + 300 µs gate per replay) may hold the H200 below boost, so hot-loop timings mispredict the scored number, and our 13-kernel graph may clock differently from vjeux's 9-kernel one.
**Measured.** `run.sh` loads each file in its own process (`prepare()`), then samples `nvidia-smi` clocks/power/util during `judge`-mode replays (`rc.Timer`) and during back-to-back `hot` replays; it prints replays/s, duty %, sm-clock p10/median/p90, power and throttle flags.
**Plan change.** Judge clock materially below hot (> 5 %) → profile only in judge mode and distrust hot-loop deltas; our row clocking lower than vjeux's at equal duty → power/occupancy joins the port plan.
Timeout 20m; output `h200/results/spec/e18-clock-power/` (`ours.log`, `vjeux.log`, JSONs, `e18_report.txt`).
