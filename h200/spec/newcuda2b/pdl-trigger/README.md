# pdl-trigger — where to put `griddepcontrol.launch_dependents` in a 9-kernel chain

**Hypothesis (CLAIMED, doc #5):** TRT-LLM reports +2.19–2.90 % from PDL, and CUTLASS/FA3 trigger at the last tile.
`griddepcontrol.wait` blocks until the predecessor grid *completes*, so the only thing a trigger placement can buy is
overlap of the dependent's PROLOGUE with the predecessor's remaining time. If that is true, `early` (trigger right
after the producing write) is the lever, `end` is nearly useless, and `entry` (the pattern the task text suggests)
must be a race. This benchmark tests all three plus a prologue sweep 0 / 1× / 2× on a 9-node graph, grid 16×128.

**What result changes our plan.** If `early_vs_end` ≲ 1.02, stop putting PDL in decode-layer PRs. If it is ≥ 1.05 and
stays correct, the actionable rule is "trigger immediately after the last write that any later kernel reads, never
later", and `end_vs_off` says how much our current serial graph leaves on the table. A RACY `entry` arm is the
cheapest detector we have for a mis-placed trigger.

**MEASURED locally (sm_120, 3 blocks × 12 reps, gate+cold-L2 replay):** `early_vs_end@p1` 0.739 REAL WIN,
`early_vs_off@p1` 0.709, `mid_vs_end@p1` 0.826, `end_vs_off@p1` 0.959, `entry@p1` 0.739 **and fails the integrity
gate on every block** (releases the dependent before the output exists). Chain cost 38.9 µs at prologue 0,
49.2 µs at 1×, 59.4 µs at 2×, so the sweep is ~1.1 µs of prologue per kernel per step. The H200 numbers are the ones
that count — the local GPU is not the judge arch.

**CLAIMED, not measured here:** the TRT-LLM +2.19–2.90 % end-to-end figure. This bench measures one chain, not a model.
