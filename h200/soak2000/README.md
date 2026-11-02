# Queued replay soak (plain scripts)
Run **on the already-authorized H200 host**, in the synced repository:
```bash
bash h200/soak2000/run_box.sh --pair problems/moe_w4a16/pubbase_20261102/keell/cand_keell_p.py moe
bash h200/soak2000/run_box.sh --pair problems/decode_layer/pubbase_20261102/keell/cand_keell_p.py decode
```
Repeat `--pair FILE PROBLEM` to run a list, stopping at its first failure.
Default: judge image, no pulls, one disposable container per pair; alternatively
`--container okc_dev` executes in an existing judge-image container. No VM actions.
`--timeout 3600` is a per-candidate watchdog, not a VM/packet budget.
Results: fresh `h200/results/soak2000_<UTC>_<unique>/`, raw log and exit status.

Direct/container CLI: `python3 h200/soak2000/soak.py FILE --problem moe --out NEW_DIR`.
Optional `--shapes 0,2-5` uses zero-based TASK.md scored indices.
Defaults: N=2000, K=16 seeded inputs, R=64, 3 synced controls/input, 512 MiB L2 read.
`--quick` uses N=200 and never qualifies as the mandatory soak.
Forward options through wrapper after `--`, e.g. `-- --quick --shapes 0`.

Weights/prepare run once. Inputs cover distributions plus empty/hot local routes.
Decode/prefill route stress repeats a dominant residual direction and selects a
reference-derived local range; it never injects routes or changes weights.
Each replay does D2D input copy -> L2 flush -> graph -> collect -> pinned D2H slot.
Only each R-replay drain synchronizes. The synced control synchronizes every replay.
All outputs, including cache writes, survive as losslessly deduplicated `.pt` blobs;
`replays.jsonl` maps EVERY queued/synced occurrence, including the first, to its blob.

PASS requires every output to pass the original problem checker AND each queued
semantic component to fit the observed synced pairwise rel-L2 diameter (+1e-12).
Counts are per occurrence; exact byte duplicates reuse the exact checker result.
MoE's checker refuses empty draws: those instead require finite, exactly-zero output.
NaN/Inf, missing routing coverage, mismatch or crash fails. Inspect `summary.json`.
`mandatory_soak_complete` additionally requires all scored shapes, N>=2000, cold L2,
and H200 sm_90. PASS covers this invocation, not all scale regimes or serving release.

Local: `OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 dev/gpurun .venv/bin/python h200/soak2000/soak.py h200/soak2000/torch_baseline.py --problem bf16 --quick --shapes 0,4 --out /tmp/soak_NEW`.
Race detector fixture: same gpurun prefix, `h200/soak2000/selftest.py --out /tmp/race_NEW`.
CLAIMED H200 wall estimates (cold build + reference checks, not kernel timings):
bf16 2–10 min, MoE 3–15 min, decode/attention 10–60 min; prefill may exceed 1 h.
Unique outputs use the unchanged checker with pure-reference memoization;
prefill archives may exceed 1 TB if every replay differs (no output dropping).
