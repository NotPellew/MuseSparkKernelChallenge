# FT-2: full timing of bf16 (r13hybrid) and prefill (hard2b) at the judge shapes (T3 builder, 2026-10-30; NOT run yet)

Companion of `h200/spec/ft1/` (decode + stack10, MoE c1b, attention hard3; another builder, not touched). Same pass structure,
same CSV columns (FT-1's `COLS`, so the two tables concatenate). Measurement only: no okc, nothing is submitted.

Files under test = the live board pins in `h200/BOARD.json` (sha256 checked by the job, exit 1 on a mismatch):
bf16 `r13hybrid` (`h200/candidates/bf16_proj/board1030_r13hybrid/cand_r13_hybrid_frozen.py`, md5 ff4ddc0f),
prefill `hard2b` (`h200/candidates/prefill_layer/board1030_hard2b/cand_vj_hard2b.py`, md5 ee8a93c7).
Shapes = every scored shape in `problems/<p>/TASK.md` (bf16: all 30 = 6 loads x 5 layers; prefill: all 8), the judge's own
batch sizes / contexts / seeds (`replica_core.Problem`).

## One job per problem, resumable
`bash h200/spec/ft2/ft2.sh <bf16|prefill> [all | p0,p1,p2,p3,report]`   env `OUT` (default `h200/results/ft2/<problem>`), `REPS`, `FORCE=1`, `NCU_TOPN`, `SHAPES3`.
A pass with a `.done_<pass>` marker is skipped; P1 resumes shape by shape (`--resume`, jsonl flushed per shape). Every step runs
in the background behind a TERM trap (the worker's `timeout -s TERM -k 10` signals only our group; pattern of
`h200/spec/c7_ncuclock/c7.sh`), and the report is rewritten after every pass, so a kill keeps what ran.

| pass | what | notes |
|---|---|---|
| P0 | `p0.txt`, `caps.env`: versions, SM clock, ncu counters allowed (`CAP_NCU`), nsys gpu-metrics supported (`CAP_GM`) | p3 / gpu-metrics are skipped, with a message, when blocked |
| P1 | clean CUDA-graph timing. Per rep: fresh input copied into the graph's static buffers (untimed) -> 300 us gate spin -> **read-only L2 flush** (`torch.sum` over a 512 MB fp32 buffer, 1 read pass; NOT the write flush `add_` / `fill_` of `problems/prefill_layer/h200_battery.py`) -> event -> `graph.replay()` -> event. Process **A** then a second process **B** (the A/A pair). bf16 200 reps/shape, prefill 30 | `time_A.jsonl`, `time_B.jsonl`, `meta_time_*.json` (incl. the bf16 route table each process's `prepare()` chose), `smi_p1A.csv`, `smi_p1B.csv` (P4) |
| P2 | `nsys --cuda-graph-trace=node`, 25 timed + 3 warm replays per shape (>= 20), one process over all shapes; three marker kernels per iteration cut the replays out of the trace; per-kernel own duration, **exclusive time rule A and rule B**, PDL overlap, gaps between kernels; then **gpu-metrics in its own run** on the 4 P3 shapes | `kernels_n.csv`, `gaps_n.csv`, `shapes_n.csv`, `n.nsys-rep`, `gm.nsys-rep`, `gm_summary.csv` |
| P3 | `ncu --set full --import-source yes --cache-control all --clock-control none --graph-profiling node`, the top-N kernels (bf16 3, prefill 6 per shape, chosen by `pick_top.py` from P2) at 4 shapes (bf16: pooler m1, unpooler m16, qkv_gate m32, pooler m256; prefill: idx 0 sliding b1 753, 3 full b4 753, 5 first-turn sliding ctx 32768 (weight 138 = the biggest), 7 first-turn full ctx 65536) + raw / source / details exports + the phase table of these kernels | `p3.ncu-rep`, `p3.raw.csv`, `p3.sass.csv`, `p3.details.txt`, `phase_*_p3.*` |
| P4 | `nvidia-smi` 100 ms log around every P1 process: busy-only SM clock (utilization >= 50 %), SW-power-cap fraction | `smi_*.csv` summarised in `checks.txt` |

## Floors
`floor_sol_us` = the judge's own formula (`reference.speed_of_light_ns`, 4.8 TB/s / 989 TFLOP/s; TASK.md's floor column is the same
number to 0.1 us; gate G1) - never ncu DRAM bytes. bf16: the one GEMM's floor sits on the **main kernel** of the shape (largest
node), every other node is excess by construction. Prefill: the formula is split into its terms (`ftlib.prefill_components`; unit
test: the term totals reproduce `speed_of_light_ns` to 1e-9) and the kernels are grouped (attention / experts / dense_gemm /
glue, `ftlib.prefill_group` by name). Group floors = max(bytes, FLOP) time of the group, so they sum to >= the judge floor.

## Pre-registered reading (before any data)
- **Gates** (checks.txt; a failed gate labels rows, it never edits numbers): G1 TASK floor vs reference formula within 1 % (+0.06 us rounding);
  G2 nsys span vs P1 clean (p50 minus replay overhead) within 3 %, else the shape's rows say "split distorted"; G3 A/A |p50_A - p50_B|
  reported per shape (median and max are this run's noise floor; claims below the judge band bf16 1 % / prefill 3 % are not claims);
  G4 <= 10 % of replays with another kernel list; G5 bf16 route table identical in A and B (the in-prepare lab can pick differently).
- **Where the time is**: per shape rank rows by `pct_if_removed` (= excess x 100 x weight / (n_loads x L_load)). A bf16 main kernel at
  <= 1.15 x floor is "at the achievable floor" (the judge copy bandwidth is 4.33 TB/s = 1.11 x SOL, `replica_core.JUDGE_FACTS`); above that its excess
  is the lever. Gap rows and PDL-wait rows are launch / overlap structure, not kernel work.
- **ncu rows are standalone** (cold L2 before every node, no PDL overlap, `--cache-control all`): the node-mode sum overstates a clean replay by ~19 %
  (MEASURED C7, `dev/kb/infra.md`). ncu durations are never timing and appear nowhere in a time column.
- Everything not measured says `not measured` (never 0). `why_hypothesis` / `falsifier_test` / `mechanism` / `sglang_us` are not this pass's job.

## Local tests (PC, sm_120; the H200 parts did not run)
`.venv-judge/bin/python h200/spec/ft_phase/test_ftlib.py` (CPU: exclusive-time rule on PDL overlap + nested kernels, replay cutting, FT-2 table incl. A/A,
smi busy-only summary, prefill component floors == reference formula, bf16 TASK floors == formula, phase classifier on synthetic SASS + the real sk2 export).
`OKC_MEM=10G PY=.venv-judge/bin/python OUT=/tmp/ft2loc REPS=8 dev/gpurun bash h200/spec/ft2/ft2.sh bf16 all` ran the full pass chain on the local sm_120
(see HANDOFF.md for what it showed). `h200/results/` is not written by local runs (OUT override).

## Box-minute estimates (CLAIMED from prepare times in the okc logs: bf16 hybrid prepare 85-104 s warm, prefill hard2b 44 s; cold first compile adds minutes)
bf16 ~20 min actual, line budget 35 m; prefill ~27 min actual, line budget 45 m. Queue lines: `#HOLD t3-ft2-*` at the end of `h200/next_window/queue.txt`.
Order in a window: after the window's decode warm-up, **before** FT-1's `t3-ft1-*` (FT-1's base-clock ncu subset can leave clocks locked if killed; this job only uses `--clock-control none`).
