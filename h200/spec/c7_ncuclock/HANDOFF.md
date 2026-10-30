# HANDOFF: C7 ncu clock check
Built 2026-10-30 (builder). Files: c7.sh (job), c7_drv.py (graph driver), c7_sum.py (summary), README.md (pre-registered reading).
Local dry-run: RTX 5070 Ti, bf16_proj cand (dev/cand_v2_fixed.py), REPS=10 ITERS=2, OUT=/tmp/c7dry: steps 1-2 (event timing, nsys,
nvidia-smi logs, summary) work; ncu steps blocked locally (ERR_NVGPUCTRPERM, no root), so the ncu flags were NOT exercised on real
ncu output; c7_sum.py's ncu-csv parser was tested on h200/results/s8d_ncu/met.csv (parses, clock columns '-' there). Decode graph
cannot run on sm_120.
Risks: (1) ncu graph-node LaunchFailed on decode (known) -> recorded in summary, not fatal; (2) nvtx variant (step 5) is a guess at
ncu's --nvtx-include syntax, harmless if it fails; (3) launch-count 400 for node mode caps at ~13 kernels x 3 replays.
Queue line is #HOLD in h200/next_window/queue.txt (label t3-c7-ncuclock-a). Results come back to h200/results/c7_ncu_clock/.
