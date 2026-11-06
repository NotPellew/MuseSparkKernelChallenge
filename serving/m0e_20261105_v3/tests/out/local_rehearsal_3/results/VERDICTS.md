# M0e v3 job: two verdicts

STAGE 2B (tiny model): STAGE 2 FAIL (condition 2, output match: not informative). Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).
STAGE 3 (real weights): NOT RUN - stage 2b did not pass: no weights fetched, no Part A or Part B

job exit 20

- 2b server: stock_a: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- 2b server: stock_b: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- 2b server: patched: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- 2b log: patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)', found []
- 2b log: patched: want 2 per-layer refusals by _check_ep, found 0
- 2b handoff: MemAvailable 25872 MiB < 180000
