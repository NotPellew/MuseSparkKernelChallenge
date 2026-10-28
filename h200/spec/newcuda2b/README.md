# newcuda2b — NewCUDA-2 mechanisms, CLAIMED → MEASURED

Five self-contained H200 microbenchmarks for mechanisms that `dev/research/NEWCUDA_2_libraries_beam_2026-10-28.md`
lists as CLAIMED (ranked #1, #5, #6, #8, #9). Each one is shaped like our hot paths: TMA + mbarrier ring pipelines
feeding a consumer, a ~9-kernel CUDA-graph chain with PDL, and a 3.5–4.3 TB/s weight stream. Every arm is CUDA-graph
replayed with a cold L2 and a 300 µs gate (the judge's shape), every number comes from ≥ 5 independent processes with
an A/A control, and `dev/tools/abstat.py` gives the verdict. Every arm must also reproduce the base arm's output
bit-exactly (`nb_common.Bench.verify`) — a mechanism that "wins" by racing is reported, flagged RACY, and weighted 0.

| dir | mechanism (doc rank) | what it decides |
|---|---|---|
| `pdl-trigger/` | PDL `launch_dependents` placement (#5) | where to put the trigger in our 9-kernel decode graph |
| `l2-prefetch/` | `cp.async.bulk.prefetch.L2` overlap (#6) | whether a compute-bound neighbour should drag the next kernel's weights into L2 |
| `setmaxnreg/` | `setmaxnreg` warp specialisation (#1) | whether the 1.74× Thor claim transfers to a 384-thread Hopper CTA |
| `elect-sync/` | `elect.sync` vs `if (lane == 0)` for the TMA issue (#9) | idiom only, or also a cost |
| `mbarrier-hint/` | `mbarrier.try_wait` `suspendTimeHint` (#8) | whether the DeepEP 10 ms hint is free, a win, or a trap |

Run one (repo root, box container):
`python3 h200/spec/newcuda2b/<dir>/<script>.py --all --blocks 5 --reps 40 --out h200/spec/newcuda2b/results/<name>`
Local smoke (sm_120, not the judge arch): prefix with `OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python`, add `--quick`.

`nb_common.py` holds the shared harness (build, block spawning, cold-L2 replay timing, A/A control, integrity gate,
abstat merge). A block 0 of each script calibrates its own workload size and writes `calib.json`, so every block times
the same amount of work.
