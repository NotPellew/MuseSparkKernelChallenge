# M0e v3 job: two verdicts

STAGE 2B (tiny model): STAGE 2 FAIL (condition 2, output match: no comparison). Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).
STAGE 3 (real weights): NOT RUN - stage 2b did not pass: no weights fetched, no Part A or Part B

job exit 20

- 2b server: stock_a: launcher /var/tmp/m0e3reh_Q6IrVL/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- 2b server: stock_b: no arm record (driver exit 137)
- 2b not_run: patched: not run: arm stock_b failed its stage 2b checks
- 2b agreement: c1: an ids file is missing; no comparison
- 2b agreement: c4: an ids file is missing; no comparison
- 2b model: the tiny model changed (or was not listed) between the first arm and the teardown
- 2b handoff: MemAvailable 26094 MiB < 180000
- 2b handoff: the stage 2b scratch (tiny model, overlay) is still present
