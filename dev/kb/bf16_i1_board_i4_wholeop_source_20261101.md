# BF16 I1 BOARD comparison and I4 restricted whole-op proposal

2026-11-01 UTC, source/stdlib implementation sub-agent only. Owned NEW
`bf16/i1_board_successor_v1/` and `bf16/i4_next_timing_proposal_v1/` are sealed;
read each detached SEAL.json for exact manifest SHA256/MD5 and payload counts.
No originals/seals/raw results/backlog/shared helpers changed. No source review
or READY claim; no torch/numpy/native/compiler/GPU/remote/git/child actions.
All Python ran through actual dev/gpurun1GiB/MAX_JOBS1, CPU/stale-cleanup opt-outs,
private ignored disk caches; cgroup memory1073741824/swap0 read back.

I1 negative/source outcome: the raw-MMA comparison's production-gain inference
is rejected; no new candidate is justified. Exact BOARD/current source hash
bdeaa739… matches manifest; historical profile selects compressed smallm2 MMA
for m1/o through outer hybrid screen and saved inner v12_o1 chain. DIAG0 is MMA,
not SIMT. It is not the raw diagnostic control: 12MiB+0.5MiB sidecar, 1024-thread
CTA/shared reduction versus raw16MiB, 128-thread MMA /256-thread FP32 SIMT.
Costs/extra layouts/startup and nearby/fallback/TP/FP32 boundaries are explicit.
Current dynamic adoption/unique residency/latency remain unknown. 13 focused
source controls pass; no original candidate module executed. BOARD_PATH_TEST.md
specifies a matched real-board-path falsifier before any isolated o successor.

Root adjudication d0f508f1… is quoted, not duplicated: diagnostic I1 gross3.326x
accepted; within-operation profile improvement observed, compute-vs-HBM cause
unproven. Kernel/runtime164104 and separate sync/overhead264 coverage must not be
overlap-summed. No board/serving gain or numeric-threshold rescue.

I4 proposal follows latest root correction: only restricted WHOLE-OP timing,
same admitted full/contact fixture, existing i4.so d7f98185…/resource168regs,
local0/oneblock/both64512word guards retained. A/AA actual baseline SGLang
BF16 dispatch vs B full consume+finish feed0, same X/W/packed metadata. Proposed
1200s cap, warm0/4escape gates, 2000queued-vs-synced each arm, six balanced blocks,
separate BOTH nsys/clocks/P4; 20 source/data controls pass. No new native/kernel/
compile or general-weight qualification. New thin remote worker still required,
not implemented or released. Original local1/cap3 and remote I4 cumulative2 intact.

REVISIT I1 on the matched BOARD projection result; do not retry rawMMA as a
production baseline. REVISIT I4 on reviewed restricted whole-op timing only.
All I0–I4 backlog, I2 prior numericPASS and old timingINVALID are preserved.
