# M0e stage 2b (tiny model): STAGE 2 FAIL (output match: no comparison; not agreement evidence)

patch md5 6afbe2f6bdd6579f4c71f4873abf3877

Condition 2 (output match): no comparison.
Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).


- server: stock_a: launcher /var/tmp/m0e3reh_Q6IrVL/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- server: stock_b: no arm record (driver exit 137)
- not_run: patched: not run: arm stock_b failed its stage 2b checks
- agreement: c1: an ids file is missing; no comparison
- agreement: c4: an ids file is missing; no comparison
- model: the tiny model changed (or was not listed) between the first arm and the teardown
- handoff: MemAvailable 26094 MiB < 180000
- handoff: the stage 2b scratch (tiny model, overlay) is still present
