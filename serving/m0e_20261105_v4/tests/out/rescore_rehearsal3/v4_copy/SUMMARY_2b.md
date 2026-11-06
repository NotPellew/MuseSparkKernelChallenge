# M0e stage 2b (tiny model): STAGE 2 FAIL (output match: not informative; not agreement evidence)

patch md5 6afbe2f6bdd6579f4c71f4873abf3877

Condition 2 (output match): NOT INFORMATIVE.
Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).

- c1: stock_a vs stock_b 0 of 3; patched vs stock_a 0 (vs stock_b 0, report only): not informative
- c4: stock_a vs stock_b 0 of 12; patched vs stock_a 0 (vs stock_b 0, report only): not informative

- server: stock_a: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- client: stock_a c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '1', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/stock_a/ids_c1.json'] is not STAGES.md's
- client: stock_a c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '4', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/stock_a/ids_c4.json'] is not STAGES.md's
- server: stock_b: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- client: stock_b c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '1', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/stock_b/ids_c1.json'] is not STAGES.md's
- client: stock_b c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '4', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/stock_b/ids_c4.json'] is not STAGES.md's
- server: patched: launcher /var/tmp/m0e3reh_uMu3vK/scratch/stage2b/launch_rehearsal.sh e384b9d61323b9771188cd26166688ec is not the pinned launch_tiny.sh
- client: patched c1: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '1', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/patched/ids_c1.json'] is not STAGES.md's
- client: patched c4: command ['python3', '-I', 'serving/tools/tiny_muse/client.py', '--concurrency', '4', '--turns', '3', '--save-ids', '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results/02b_tiny/patched/ids_c4.json'] is not STAGES.md's
- log: patched: want exactly one per-rank summary '[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)', found []
- log: patched: want 2 per-layer refusals by _check_ep, found 0
- handoff: MemAvailable 25872 MiB < 180000
