# timing_table: the lowest-level per-operation timing table, by script

`build_table.py` produces Yannic's "lowest-level per-operation timing table" (windowB_spec ADDENDUM 1; reviewer: KernelLab).
**Every number is copied from a raw file or computed by this script; no human or agent writes or edits a number.** The three
free-text columns `why_lost`, `needed`, `how_to_cut` are always empty here: the blind agents fill them later.

Python stdlib only (numpy is not needed), CPU only, no torch (the reference formulas are loaded from `reference.py` by AST).
No box, no okc, no git.

```bash
cd dev/research/timing_table
python3 build_table.py --sample                         # every configs/sample_*.json -> out/
python3 build_table.py --config configs/X.json --out out/
python3 -W error::ResourceWarning -m unittest discover -s tests          # 31 tests (also green under .venv-judge/bin/python)
```

## What it outputs (per config; `<table>` = config `table`)
| file | content |
|---|---|
| `<table>_numeric.csv` / `.md` | the COMPLETE numeric table, sorted by time to gain (nominal floor) biggest first. CSV has every column; the md a readable subset |
| `<table>_agent.csv` / `.md` | the grouped agent table: one `GROUP` row per kernel-phase across shapes (per-shape `us@`, `floor_nom_us@`, `ratio_nom@`, `gain_nom_us@` columns) + `SHAPE` own rows (reason in `own_row_reason`) |
| `<table>_shape_totals.csv` | per shape: replay span / clean event, summed byte + FLOP floors, reference bound, nsys-vs-event check, smi context, notes |
| `<table>_checks.json` | machine-readable floor-sum numbers (used by the unit test) |

## Column definitions (numeric table)
- `op_type`: `kernel` (one kernel of the replay), `group` (a role seen in > 1 kernel, e.g. prefill's cuBLAS GEMMs: ONE row carries the floor, member rows say "n/a (in group row)"), `gap` (launch gap before a kernel), `phase` (inside a kernel), `residual` (clean event time minus the stamped window; a measurement-basis remainder, no gain).
- `clean_us`: the time number. Kernel rows: **rule-A exclusive time from the clean nsys node trace** (the "clean kernel split from nsys") or the clean CUDA-graph event time of the unstamped arm; judge-profile sources are PROFILER times and say so in `clean_pass` ("NOT clean"). Phase rows: stamp phase µs. `clean_source` = file(s), `clean_pass` = which pass and method. `phase_split_source` / `phase_split_pass` = where a phase split came from (stamps / ncu-share / nsys).
- `dur_us`, `excl_rule_a_us`, `excl_rule_b_us`, `overlap_us`: node duration; exclusive time with PDL overlap credited to the predecessor (A) or the successor (B), exactly `d0_chain.py`'s two rules (test: A equals the nsys `summary.txt` exposed column; A and B equal `d0_chain.py`'s dense excess at T1/T8/T16).
- Floors: `bytes_floor_mb`, `flop_floor_gflop`; `byte_floor_*_us`, `flop_floor_*_us`; `floor_*_us` = the max (the binding one); `binding_*` = `bytes` / `flops` / `none`. Two versions: **nominal** (4.8 TB/s, 989 TFLOP/s = the reference SOL basis) and **achievable** (bytes at the measured single-kernel streaming curve of job 0245 = `dev/kb/decode_layer.md` D-RF-ROOF: 2.45 / 3.37 / 3.79 / 4.10 / 4.18 / 4.27 TB/s at 4 / 12.6 / 28.5 / 61 / 87 / 128 MB, log-interpolated, clamped; **PLACEHOLDER until window B's SOL stream arm**; the FLOP side is the nominal rate). ncu dram bytes are never used.
- `excess_ratio_*` = clean / floor. `verdict_*`: `optimal` if clean ≤ 1.05 × binding floor, else `time to gain X us (Y% of shape)`; `gain_*_us` = max(0, clean − floor); `gain_*_pct_of_shape` against the shape total (nsys replay span, or judge median for profile sources). `gain_rule_b_nominal_us` = the same gain with rule-B time.
- **Phase rows from ncu PC-sampling SHARES are descriptive only** (reviewer must-fix): phases overlap (loads under MMA) and a stall is charged to the waiting instruction, so verdict and gain cells read `n/a (share only)`, `clean_us` is empty, `phase_share_pct` holds the share and `phase_us_share_x_clean` = share × the kernel's clean µs ("ncu-proportion × clean time", labelled so). Only **stamp** phases (in-graph globaltimer) or a causal arm (`method` in the phase source) carry a gain. A stamp phase's floor = the kernel floor × `floor_frac` (MoE: phase A = 2/3, B = 1/3 of the expert weights; other phases 0 = pure overhead).
- `time_moved` / `time_moved_detail`: `YES` when rule A and rule B differ by > 10 % (and > 0.05 µs) i.e. the row's time depends on which neighbour is credited for PDL overlap; `unknown` for sources without a node trace.
- `role`, `role_source`: which reference components the kernel computes (tt/roles.py); `floor_note` states the components and assumptions (router GEMM folded into the pooler kernel when no explicit router kernel exists; glue kernels split the activation traffic).
- Shape-total row (in `_shape_totals.csv`): summed per-kernel floors; **unit test: max(Σ bytes/4.8 TB/s, Σ FLOPs/989 TFLOP/s) over the kernels of a shape equals the shape's `speed_of_light_ns` within 1 %** (equal to float precision in all 41 sample shapes: 5 stack8d nsys shapes, 24 decode judge shapes, 8 prefill shapes, 2+2 MoE shapes). The sum of per-kernel BINDING floors can exceed the bound (up to +6 % on verify-32) where kernels bind differently; the total row reports it.
- The router terms of the reference (`router_load`, `router_distinct`, the judge's hidden task.yml values) are recovered by inverting the judge's `speed_of_light_ns` (stated in the shape-total detail: "touched experts 1.875 IMPLIED"); without a judge value the reference's lower-bound values are used. The unit test `test_components_equal_reference_branches_without_judge_terms` checks the components against the reference's own byte and FLOP branches independently of that inversion.

## Sorting and the agent table
Numeric table: by `gain_nominal_us` descending; rows without a numeric gain (share-only phases, group members, residuals) last, by clean µs. (Open point: nominal vs achievable as the sort key; both gains are columns.)
Agent table: group key = (problem, candidate, op_type, role, phase). Own `SHAPE` rows for a shape that (a) changes the binding floor against the group's usual one, (b) has an excess ratio > 2 × the group median, (c) has the time-moved flag, (d) is in the candidate table's top 10 by µs to gain.

## Input formats (readers in `tt/readers/`, registered in `tt/inputs.py`)
A config (`configs/*.json`) lists `inputs` by `kind`. New window-B formats = one function + one `@register("kind")`.

| kind | file | format / expected from window B |
|---|---|---|
| `nsys_trace` | `…_cuda_gpu_trace.csv` | `nsys stats --report cuda_gpu_trace --format csv` of a run that replays the CUDA graph N times with `--cuda-graph-trace=node` and a flush kernel (name regex `flush_pattern`, default `replica_flush`) before each replay. Used columns `Start (ns)`, `Duration (ns)`, `GrdX`, `Name`. Replays whose kernel sequence differs from the first are dropped; numbers are medians. Expected FT-1/FT-2 **P2** format. Spec: `{"path", "shape": {case}}` |
| `c7_event` | c7 `summary.txt` | line `C7_TIME reps=N median_us=… min_us=…` |
| `clean_json` | FT-1/FT-2 **P1** | `tt-clean-v1`: `{"format":"tt-clean-v1","candidate","problem","pass":"P1","shapes":[{"case":{…},"median_us","n","iqr_us","smi":{…}}]}`. Gives the clean event time per shape (checked against the nsys span: ±3 % else "SPLIT DISTORTED") |
| `smi` | `clk_*.csv` | `nvidia-smi --query-gpu=…clocks…,clocks_event_reasons.active,utilization.gpu` lines: `time, <sm> MHz, <mem> MHz, 0x<reasons>, <util> %`; busy-only clock + SW-cap fraction |
| `judge_profile` | `profiles/<cand>.<job>.json` | okc profile: `benchmarks[]` (case, median_ns, speed_of_light_ns) + `profiles[].report` (kernel table). `"sol_only": true` reads only the reference bound (the SOL is a property of the shape; used to pin the router terms of a node-trace candidate) |
| `ncu_sass` | `sec.sass.csv` | ncu SourceCounters per-instruction CSV (`Kernel Name` row, `Address,Source,Warp Stall Sampling (All Samples),…` header). Kernels in tag order (consecutive duplicates collapsed); stall samples by SASS opcode class. **Shares only.** Window B's `ft_phase` output goes through the same reader (or the generic `phases_json` with `"method":"ncu_share"` + `"share"`) |
| `stamps_r3z` / `stamps_v3p` | round3z / v3p result JSON | c1b MoE stamps (CTA-median stamp medians; a phase = difference of two stamp medians, mean over processes) |
| `phases_json` | window-B stamp builds (stack9 decode stamps, A1 attention, c1b STP) | `tt-phases-v1`: `{"format":"tt-phases-v1","candidate","problem","source","shapes":[{"case":{…},"kernel_role":"moe","kernel_clean_us":46.3,"phases":[{"phase","us","method":"stamps|ncu_share|causal","share","floor_frac":{"bytes":f,"flops":f},"pass","note"}]}]}` |

`case` fields: decode/prefill `{batch, ctx, layer, q_len, spread, load}`; MoE `{bs, sharding}`; attention `{batch, ctx, heads, layer, q_len, spread}`; bf16 `{m, layer}`.
Floors come from `problems/<p>/reference.py` (decode: `problems/decode_layer/reference.py`; bf16: root `reference.py`) via `tt/refmodel.py`, which evaluates the module constants and execs the reference's own `speed_of_light_ns`; `tt/floors.py` splits its terms by component.

## Status of the sample inputs (existing window A and earlier data)
| sample | inputs | what is real, what is a placeholder |
|---|---|---|
| `stack8d_decode` | `h200/results/s8d_nsys` (T1/T8/T16/T128/T256 sliding), `c7_ncu_clock` (T1 clean event 69.92 µs + smi), `s8d_ncu/sec.sass.csv` (sk2 SASS shares at T1/T8/T16), judge SOL from the v2bw4 profile | kernel/gap µs, rules A/B, time-moved, floors nominal = real. PLACEHOLDER: no clean event time except T1; achievable curve; ncu shares only for the 4 sk2 kernels at 3 shapes; no phases for moe_fused/attn/boundary; full-attention layers and the second candidate (stack10) have no node trace |
| `moe_c1b_phases` | `round3z_pad` (bs 8/16, 2 processes), SOL from a MoE judge profile | phase µs = stamps of arm V1s (+2.0/+3.2 µs vs the clean arm); kernel = clean event of V1n incl. launch ramp. Placeholder: shapes bs 1/32/128/256 |
| `moe_v3p_phases` | `v3p_2026-10-30` | exercises the second stamp reader on the fp_stream design (NOT c1b) |
| `v2bw4_judge_profile`, `stack10_judge_profile`, `prefill_judge_profile` | okc profiles | reader + role + floor test over all 12 / 12 / 8 judge shapes. Times are PROFILER GPU times (PDL waits included), not clean; no time-moved, no gaps; the prefill cuBLAS roles are placeholders until FT-2 |

## Role table (tt/roles.py)
`SK2_ROLE` maps the first 7 template integers of an `sk2_kernel` instantiation to a role (evidence: stack8d grids and ncu DRAM bytes, D0 ROLES, time ranking in the judge profiles); `NAME_ROLE` maps library/other kernels. An unknown kernel becomes `unmapped` with floor 0 and a note, and the unit test fails on any unmapped kernel in the samples. **Verify against the real FT-1 kernel list.**

## Files
`build_table.py` CLI · `tt/refmodel.py` reference loader · `tt/floors.py` floors + achievable curve · `tt/roles.py` roles + shape registry · `tt/pdl.py` two PDL credit rules · `tt/readers/*` · `tt/inputs.py` config → observations · `tt/table.py` rows, verdicts, flags, sorting · `tt/grouping.py` agent table · `tt/writers.py` · `configs/sample_*.json` · `tests/` · `out/` sample outputs · `HANDOFF.md`.
