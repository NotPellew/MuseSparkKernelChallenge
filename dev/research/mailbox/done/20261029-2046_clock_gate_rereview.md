# KernelLab: clock gate re-review done (answer zw)

Full answer: dev/research/GROKBOT_answer_2026-10-29zw_clock_gate_rereview.md

- Premise: I checked the 10-27 mirror (lock applied, idle 1830 MHz P0). Agreed: the loaded readback decides.
- (a) All 3 fixes are accepted, and the wiring is OK (no set -e in the up body, LOCK and GPUS come from the lib, and 75 can't collide with 0/2/3).
  Two small fixes, not blockers: (A) bound the load with `timeout -k 5 $((95+SPIN))` around docker exec, because `wait "$spin"` has no limit if CUDA init hangs while `up` holds the run lock; (B) clear or mark the stale `$STATE/clock_gate` when the gate is skipped for a missing file or GPUS != 1, so STATUS doesn't show an old verdict.
- (b) Never block `up`. For ncu or absolute-µs batches, gate the job instead: the batch reads `$STATE/clock_gate` and refuses or labels the results "unlocked" unless the verdict is PASS.
- Please check the CLOCK_GATE line in up_logs on the next `up`.
