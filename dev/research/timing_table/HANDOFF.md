# HANDOFF: dev/research/timing_table (Sonnet 5.5 builder, 2026-10-30 ~23:00 UTC; CPU only, no box/okc/git)

## State: readers for FT-2 / ft_phase / FT-1 P1 DONE (see the Window-B section at the end); WAITING for the first real window-B files
`build_table.py` + readers + 66 unit tests (31 original + 35 zz) + README + sample outputs (`out/`) exist and pass (python3 and `.venv-judge/bin/python`;
`python3 -W error::ResourceWarning -m unittest discover -s tests`). Re-running `python3 build_table.py --sample --out out/` is
deterministic (diffed twice). Nothing in `h200/spec/ft1|ft2|ft_phase/` was read or touched (they did not exist yet).

## What window B must deliver for the real tables (the readers are written against GUESSED formats; check each)
1. **FT-1/FT-2 P2 nsys node trace** as `nsys stats --report cuda_gpu_trace --format csv` per shape with a flush kernel before each
   replay (the s8d_nsys format). If the flush kernel is named differently set `flush_pattern` in the config's `nsys_trace` spec.
   Needs `--cuda-graph-trace=node`; one CSV per shape (the reader takes one shape per file).
2. **P1 clean timing** either as the c7-style `C7_TIME` line or (better) one JSON in `tt-clean-v1` (README). Without it the
   total row cannot do the "nsys within 3 % of P1" check.
3. **Stamps**: `tt-phases-v1` JSON (README) from the stack9 decode stamp build, A1 attention, c1b STP; or add a reader beside
   `stamps_r3z`. A stamp phase needs `floor_frac` to get a phase floor (MoE: A = 2/3, B = 1/3).
4. **ft_phase** (ncu PC sampling): the `ncu_sass` reader takes the SourceCounters per-instruction CSV; if the builder emits
   per-phase shares directly use `phases_json` with `"method":"ncu_share"` and `"share"`. Shares never get a gain.
5. **SOL stream arm**: replace `BW_CURVE_MB_TBPS` in `tt/floors.py` (and `BW_CURVE_CITE`) with the measured curve; the FLOP side of the
   achievable floor still equals nominal (no measured tensor-rate curve).
6. Candidate configs: copy `configs/sample_stack8d.json`, point `inputs` at the window-B files, one config per candidate
   (5 problems + decode stack10 / v2bw4). bf16 / attention / MoE-problem kernels are single-kernel (role by problem).

## Open points (decisions or checks needed)
- **Sort key**: the numeric table sorts by gain vs the NOMINAL floor (hard limit). Sorting by the achievable floor puts "at the practical
  floor" rows last; both gains are columns. Yannic/KernelLab to pick.
- **Floors of latency-bound kernels are loose** (attention at T1: floor 0.1 µs vs 5 µs measured): "time to gain" is an upper bound on what
  a floor argument allows, not an achievable saving. Boundary/glue kernels and launch gaps have floor 0 (the measured graph-node launch
  floor 0.59/0.66 µs from k-graphfloor is NOT applied).
- **MoE byte floor** uses the touched-expert count implied by the judge's `speed_of_light_ns` (mean-based, hidden task.yml values), not the
  routing of the traced run. Marked per shape ("IMPLIED").
- **Router GEMM** is folded into the pooler kernel when a trace has no kernel with role `router` (ASSUMPTION from the pooler's extra
  `(bool)1,(bool)1` template flags and the missing router kernel at T <= 16; confirm with the FT-1 kernel list / source).
- **Role table** (`tt/roles.py`) is keyed by kernel template ints and names seen so far; prefill's cuBLAS GEMMs only get a group floor.
  New candidates (e.g. stack9/stack10 variants) need rows; the tests fail on an unmapped kernel in the samples.
- **ncu SASS classes** are coarse: the catch-all "dequant / ALU / address math" holds 80 % of the stall samples of the sk2 kernels (stalls are
  charged to the waiting instruction); descriptive only, as required. A finer attribution (SASS range -> loop phase) is the ft_phase builder's job.
- **Stamps**: MoE c1b phases are differences of CTA-median stamp medians (not medians of per-CTA differences), the stamped arm is +2.0 /
  +3.2 µs slower than V1n, and the kernel row is a graph EVENT time (includes the launch ramp); `residual` row shows clean − stamped window.
- Judge-profile samples (v2bw4, stack10) show PROFILER time (PDL waits included): they test readers/roles/floors only; the real tables for
  those candidates need FT-1 P1 + P2. The prefill profile lists only the top kernels ("... N more hidden", noted per shape).
- The time-moved flag is per row (|A − B| > 10 % and > 0.05 µs); it does not say WHICH neighbour received the time (derive from the
  adjacent rows' A/B if needed). Phase rows have no time-moved flag.
- The per-group "Σ gain" of the agent table is an unweighted sum over shapes; the weighted sum is the extra column `gain_nom_score_pct_sum` (zz-7).

## Changes for zz (2026-10-30, Sonnet 5.5 builder; details in README "Changes for zz")
Done: F1 kernel column, sort-basis switch (`achievable_source`), `floor_kind` + `latency_floor` (measured no-op only), actual-touched-experts (`routing_json`) with the implied count kept, explicit `router_folded_into_pooler` flag (+ per-shape overrides, build fails on a contradiction), unmapped-kernel test, `moved_to_from`, score-weighted columns (`score_weights`). New proposed file formats: `tt-stream-v1`, `tt-noop-v1`, `tt-routing-v1` (`tt/readers/measured.py`): window B's builders must write them (or a reader is added). Not yet exercised on real window-B data: stream-arm and no-op files and the routing files only exist as synthetic test fixtures; the router flags of the samples are set by me from the sample traces (verify against FT-1's kernel list).
Closed open points above: sort key (switch), floors of latency-bound kernels (flag + measured no-op input), MoE actual routing, router assumption (flag), time-moved neighbour (column), weights (extra columns, per problem from the profile JSON). Still open: the "0.222 %/µs" reading (load factor vs per-shape, README zz-7); the GROUP cell of a role sums the kernels of one role per shape (changed from "first kernel only"); the CLI does not abort on an unmapped kernel (the test does).

## Do not
Hand-edit any number in `out/`; add free text to the three agent columns here; use ncu dram bytes as a floor; give a share-only phase a gain.

## G1 (KernelLab zza, applied by T3 2026-10-30 ~23:35 CET)
The agent table now carries `floor_kinds` + `floor_note` (GROUP: the set over its members; SHAPE: the row's own). `binding_modes` follows floor_kind: a member with floor_kind `none` shows as `none (ceiling)` (and `latency` as `latency`), never as its nominal byte binding, so the blind agents see the same floor status as the numeric table. tt/grouping.py d28f6e9d; new test tests/test_g1_floor_kind_agent.py 17ff8c08; **68 tests OK**; samples regenerated, deterministic (two runs diff clean); stack8d agent table: 14 `none (ceiling)` cells.


## Window-B readers (Sonnet 5.5 builder, 2026-10-31; CPU only; nothing under h200/spec/ touched)
**Read `WINDOWB_GAPS.md` first** (gap list B1-B6 with the exact box-side changes). Summary of the state:
- DONE: kinds `ft_clean`, `ft_nsys`, `ft_phase`, `ft1_clean`, `stamps_* phases_only`, `smi min_util`; `roles.case_from_label` (all 5 problems, TASK rows == board-profile shape ids, tested); role `aux`; KernelLab must-fix 1 (share rows labelled "ncu-proportion x clean time (overlap not resolved)", gain "n/a (share only); gain: kernel-level only"); floors still all computed here (test: equal FT-2 `ref_floor_us` to 1e-6, `floor_sol_us` within 1 % + 0.06 us; 6 of 30 local bf16 shapes are > 1 % relative only because TASK.md prints 0.1 us); sample configs on the local FT-2 bf16 files (real) and SYNTHETIC-SASS phases; `configs/windowB/*.json` templates; 102 tests (68 before).
- Fixtures: `tests/fixtures/ft2_bf16_local/` (REAL local sm_120 FT-2 files), `tests/fixtures/ft_phase_synth/` (real phase_report path on SYNTHETIC SASS; regenerate with `tests/make_phase_fixture.py`).
- OPEN (need T3 / box): B1 actual routing for prefill + the traced inputs (ftdrv.py), B2 P1 for attention/moe/decode/stack10 (FT-1 or a phase.sh pass), B3 stream arm + no-op files, B4 decode stamp phases (no reader/writer), B5/B6 minor columns. Not tested on any H200 file (none exist); FT-1 format read from source only.
- First thing after the window: mirror the results, build the 6 templates, run `table.unmapped_kernels(rows)` on each (hidden kernels of the board profiles are unknown), read `checks.json`.


## Option 2 desk tools (Sonnet 5.5 builder, 2026-10-30 ~23:50 UTC = 2026-10-31 ~00:50 CET; CPU only, nothing under h200/spec/ touched)
**Done (127 tests, was 102; green under python3 (1 skipped: the numpy-only decode-npz test) and `.venv-judge/bin/python`; `build_table.py --sample` output byte-identical to `out/`).**
- `tools/ft1_phase_split.py`: FT-1 P3 `ncu_node.ncu-rep` -> ft_phase-format rows + FT-2-format bridge files of FT-1's P2 split (README "Option 2 desk tools"). `tools/ft1_stamp_phases.py`: FT-1 P1s stamps -> `tt-phases-v1` with FT-1 rule 8. Templates `configs/windowB_ft1/{decode_board,decode_stack10,moe,attention}.json`. Fixture builder `tests/make_ft1_phase_fixture.py`; tests `tests/test_ft1_phase_tools.py` (25).
- Reader/table changes (all backwards compatible, the 102 old tests untouched): `ft.read_phase_csvs`/`align_blocks`/`phase_obs` (`nsys_pos` alignment, `no phase data` rows -> method `no_data`), `table.py` (`no_data`, `stamps_aa_fail`, one residual per stamped kernel), `stamps.read_generic` (`kernel_pos`).
- MEASURED (REAL file): `ncu -i` export of box reports works locally: `sec.ncu-rep` 12 results = 12 SASS blocks, `node_none.ncu-rep` 21 = 21 (no SourceCounters: header `Address,Source` only -> no-data rows); SASS block i = raw-page result ID i; real nsys names (C7 trace) match the real ncu names exactly for 4/4 board-side results, the sec results 4-7 only by FT-1 `short` name (trailing bool template args differ). Stamps: s9_restamp rule 8 passes (A/A +0.13/-0.41/-0.46 %), round2 MoE STP fails all three shapes (+3.7/+3.1/+3.4 %, V1s vs V1n).
- SYNTHETIC: the `_ft1_marker` results, the P3/P2 plans and pick.json of the fixture (formats read from `ft1_drv.py`/`ft1_pick.py`); the pairing sec-SASS x C7-trace is a test pairing, not one FT-1 run. One ad-hoc check on FT-1's OWN local run (`/tmp/ft1_local/attn`: real plan, pick, P2 sqlite with markers and 24 replays) with a synthetic ncu part: 12 results -> 4 segments, 0 warnings.
- NOT tested on any FT-1 H200 file (none exists). **First thing after the window:** the commands in README; read `phase_split.md` (warnings!) and `stamp_phases.md` per problem before the tables.
- **Likely FT-1 problems found while reading (not fixed, h200/spec is pinned):** (1) `ft1_report.ncu_side(d/"p3","node",s)` reads `plan_node.json`, `ft1.sh` writes `plan_ncu_node.json` (MEASURED file name in /tmp/ft1_local/attn/p3; the csv name `ncu_node.csv` matches) -> FT-1's own ncu mechanism column will stay empty; workaround after the window: `cp p3/plan_ncu_node.json p3/plan_node.json` (same for base/graph) and re-run `ft1_report.py`. My tool reads `plan_ncu_node.json` directly. (2) `ft1.sh` never exports the SASS page for P3 (only P0 does): the tool exports it from the `.ncu-rep` with the local ncu. (3) the committed `h200/results/s8d_ncu/sec.sass.csv` is the export of `sec.ncu-rep` twice in one file (63,232 lines = 2 x 31,616; 24 blocks for 12 results); never use it as a one-per-result list.
- Open: decode stamp phases are two rows per kernel (PDL wait floor 0 = upper bound; work incl. tail floor = whole kernel floor); MoE rule 8 will probably fail on FT-1's data too (same V1s build) -> MoE phases stay kernel-level; stack10 `stamps_s10` untested (falls back to s9 = PROXY label).
