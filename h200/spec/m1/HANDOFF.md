# HANDOFF: M1 MoE ncu (window B, Q2)
Built 2026-10-30 (builder, Sonnet 5.5). Files: m1.sh (job), m1_drv.py (driver), m1_loops.py (post-processor), README.md (pre-registered reading), MD5SUMS.
Queue line: `#HOLD t3-m1-b ...` at the END of h200/next_window/queue.txt. Results land in h200/results/m1_moe_ncu/ (summary.txt first).
Status: NOT RUN. Local: py_compile of the driver, `bash -n` of the job, m1_loops.py on a real H200 sass.csv of another kernel (s8d).
UNTESTED (cannot be tested here): the ncu invocation on moe_fused (cooperative launch under kernel replay; --section names are from ncu 2026.3.1's list and the
set `full` of the box's ncu; the box ncu version is unknown), the WGS build and run of c1b, the opcode-class numbers on the real SASS (the 324-instr loop
detection is tested on the static cuobjdump only through sass_loops.py, not through the ncu csv path).
Risks: (1) cooperative moe_fused + ncu kernel replay: if ncu fails the job records it and the summary shows 'NO tensor-core loop found'; then run the same
driver with `--replay-mode application` or --set full (edit NCU args in m1.sh, `ncu_run`). (2) the stage-loop finder assumes BRA targets are printed as absolute hex
addresses as in the s8d csv. (3) 3 launches per bs: the per-launch blocks are all printed, compare them. (4) ncu `--cache-control all` is used in addition to the driver's
read-only flush: the first guarantees the same cold L2 in every replay pass. (5) If the cache of the WGS module is cold, process 1 compiles it (~3 min); the job timeout covers it.
Do not retry / extend without a new question: probe_h5 alu/mma arms (0527) were not rebuilt.
