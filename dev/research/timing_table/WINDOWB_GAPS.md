# Window-B input audit for build_table: what FT-2 / the phase pass write, what is missing

Sonnet 5.5 builder, 2026-10-31 (CPU only; nothing under `h200/spec/` was touched). Sources read: `h200/spec/ft2/{README.md,ft2.sh,ft2_report.py}`, `h200/spec/ft_phase/{README.md,HANDOFF.md,ftdrv.py,ftlib.py,nsys_report.py,phase_report.py,phase_attr.py,phase.sh}`, `h200/spec/ft1/{README.md,HANDOFF.md,ft1_drv.py,ft1_common.py}` (read-only; FT-1 is still being built, its format is read from SOURCE, never from a run).
Labels: **MEASURED** = checked on a real file or by a test in this repo; **CLAIMED** = read from code/docs, not yet seen in data.

Real data available: the LOCAL FT-2 bf16 run on an RTX 5070 Ti (sm_120, 8 reps; `tests/fixtures/ft2_bf16_local/`). No H200 file of FT-2 / the phase pass / FT-1 exists yet; no phase CSV exists (ncu counters blocked on the PC), so the phase fixture is the real `phase_report.py` path on SYNTHETIC SASS (`tests/make_phase_fixture.py`).

## 0. Headline: gaps that need a BOX-SIDE change before the window

| # | gap | consequence if left | fix (file, line, field) | blocks |
|---|---|---|---|---|
| **B1** | **Actual MoE routing is written by nothing in FT-2 / the phase pass** (MEASURED by reading `ftdrv.py`: `prob._fields()` returns only `{"local_start"}` for decode/prefill, none for MoE; `floors_of()` feeds those fields to `speed_of_light_ns`, so `ref_floor_us` is the formula with the router terms at their lower bounds, and `task_floor_us` is the printed TASK floor; neither tells the touched experts). FT-1 P1 writes `routing {routes, distinct, src}` per shape and side for **moe and decode only** (`ft1_drv.py routing_stats`, input = the judge case seed, not the phase pass's `stable_seed(label)` inputs; attention/prefill/bf16: none) | prefill (FT-2) has no actual routing; moe/decode get it from FT-1 for another input than the traced one. Floors fall back to the IMPLIED (SOL-inverted) touched count, labelled `IMPLIED` in every row | `h200/spec/ft_phase/ftdrv.py`: after line 240 (`pool = [...]`) compute, for each pool input, the local routes and distinct experts exactly as `ft1_drv.routing_stats` does (moe: `data["topk_ids"]` ids 0..31; decode/prefill: `find_ids(side.call(d), T)` with `(ids - fields["local_start"]) % 256 < 32`; `None` when no `(T,8)` int32 output exists) and add `"routing": [{"routes": int, "distinct": int, "src": str}, ...]` (one entry per pool input) to the `rec = {...}` at line 285 (time mode). Reader already built: `ft_clean {"routing": true}` (mean over the pool; test `FtRoutingProposed`) | prefill + moe + decode actual routing |
| **B2** | **P1 clean time exists for bf16 / prefill only (FT-2). The phase pass writes only nsys times for attention, moe, decode, stack10** (`phase.sh` passes: warm, times (= nsys), ncu, report; no `--mode time`). The shape-total row then has no clean event time and no "nsys within 3 % of P1" check | those four problems rely on FT-1's `p1/time_main.json` (reader `ft1_clean` built, CLAIMED format). If FT-1 is not run in the same window, the four tables have no P1 | **option A (no box change):** run FT-1 P1 (`ft1.sh`), use `ft1_clean` (configs/windowB/*.json do). **option B (box change, makes the phase pass self-contained):** `h200/spec/ft_phase/phase.sh`: add a pass `p1` that copies `ft2.sh` lines 66-67 (`ft_step_smi p1A ... ftdrv.py --mode time --tag A --reps $REPS --resume`, same for B). Output `time_A/B.jsonl` + `smi_p1A/B.csv` is read by `ft_clean` as is | P1 of attention/moe/decode/stack10 |
| **B3** | **No SOL stream arm (`tt-stream-v1`) and no no-op launch (`tt-noop-v1`) is written by any of FT-1 / FT-2 / ft_phase** (grep of `h200/`, `problems/`: nothing writes these tags) | `achievable_source` stays the job-0245 PLACEHOLDER curve and sort stays nominal; no row can get `floor_kind=latency`, latency-bound rows read `none (ceiling)` | a separate small driver (outside these two jobs) writing the two JSON files in the formats of `tt/readers/measured.py` (docstring) | achievable floor, latency floor |
| **B4** | **Decode per-kernel stamp phases (the only per-phase time-to-gain source) have no reader and no writer for the build_table format.** `phase.sh decode stamp` runs `stamp_drv.py` + `stamp_sum.py`; `summary.txt` is the lever-A analysis (routing-CTA D/S), not PDL-wait/work/tail per kernel; FT-1's `ft1_stamps.py` computes PDL-wait/work/tail per kernel but into FT-1's CSV (`kind` busy/phase rows) | decode / stack10 phase rows stay share-only (`gain: kernel-level only`); no per-phase gain for decode | write `tt-phases-v1` (README) from the stamp npz (`ft1_stamps.py` has the per-kernel split) or add `stamps_ft1_csv` reader once FT-1's CSV is real. Not done here (FT-1 in flux) | decode/stack10 stamp phases |
| B5 (minor) | phase CSV has no nsys ordinal / full kernel name; its `kernel` column is the name cut at the first `(`, so every `sk2_kernel<(int)...>` / `lsk_kernel<(int)...>` instantiation looks the same (MEASURED on the real `s8d_ncu/sec.sass.csv` and `s8d_nsys` names) | the reader aligns by name + the row's `kernel_clean_us` = the nsys `dur_us` (3 decimals) and falls back to name-only / ordinal; wrong only if two same-name kernels of one shape have the same duration to 0.002 us (then the order decides) | `h200/spec/ft_phase/phase_report.py` line 144 (`ctx = {...}`): add `"nsys_ordinal"` (return the matched index from `align_times`, line 68) and the full kernel name; optional | none (works without) |
| B6 (minor) | `kernels_n.csv` has no grid size | only needed for a per-grid no-op latency floor (`tt-noop-v1.per_grid`) | `nsys_report.py` `write_tables`: add `grid` (`ftlib.read_nsys_trace` already parses `GrdX`) | per-grid latency floor |

Everything else below is covered by the readers/configs that exist now.

## 1. Field-by-field gap list per problem

Legend: ✓ written by the job and read; **cfg** = comes from the config / repo files (not a job output); ✗ = gap (see B-number).
FT-2 = `h200/results/ft2/<bf16|prefill>/`; PH = `h200/results/ft_phase/<key>/` (`times` pass nsys tables, ncu `phase_<key>_c<N>.csv`); FT-1 = `h200/results/ft1/<decode|moe|attn>/p1/time_main.json`.

| field build_table needs | bf16 (FT-2) | prefill (FT-2) | attention (PH + FT-1) | moe (PH + FT-1) | decode v2bw4 (PH + FT-1) | stack10 (PH + FT-1) |
|---|---|---|---|---|---|---|
| shape case from label / idx | ✓ `time_A.jsonl label` → `case_from_label` (MEASURED on the local file; test: all 5 problems' TASK rows ↔ board-profile shape ids identical) | ✓ same | ✓ | ✓ | ✓ | ✓ |
| per-kernel dur, rule A, rule B, overlap, gaps, span, n replays | ✓ `kernels_n/gaps_n/shapes_n.csv` → `ft_nsys` (MEASURED local) | ✓ CLAIMED (same code) | ✓ CLAIMED `ft_nsys` | ✓ | ✓ | ✓ |
| clean event time P1 (+ A/A) | ✓ `time_A/B.jsonl` → `ft_clean`, clean = p50 − overhead (MEASURED equal to `ft2_report` totals on all 30 shapes) | ✓ CLAIMED | ✗→B2 (`ft1_clean` from FT-1, CLAIMED format) | ✗→B2 | ✗→B2 | ✗→B2 (side `cand`) |
| smi / clocks (P4) | ✓ `smi_p1A.csv` (same line format; FT busy = util ≥ 50, handled by `min_util`; MEASURED n_busy and median equal `ftlib.smi_summary`) | ✓ | FT-1 `clk_*.csv` via `ft1_clean {"smi"}` (not in PH; CLAIMED file name) | same | same | same |
| role of each kernel | bf16 H200: all 30 board shapes list ONE kernel, all map to `proj`; zero-fill/memset nodes → new role `aux` (floor 0, whole time = ceiling; evidence: candidate source `rk_zero<<<>>>(out)` before the atomic GEMM). `_tmap_kernel` is the Triton GEMM (MEASURED: local run), not aux. CLAIMED: other aux names on the H200 | `NAME_ROLE` over the 8 board shapes of hard2b: nvjet/cublasLt → `dense_group` (group floor), moe_fused_persistent → moe, attn_* → attn, boundary/gather/route/combine/qk_prep → glue (MEASURED: none unmapped). The profile lists only the top kernels per shape ("N hidden"): the hidden ones are unknown → **run `table.unmapped_kernels(rows)` right after the window** | ✓ `attn_kernel<…>` (single-kernel problem) | ✓ `moe_fused<…>` | ✓ `SK2_ROLE` + `NAME_ROLE` over the 12 v2bw4 board shapes (MEASURED none unmapped) | ✓ same table; stack10's sk2 instantiations are not in the board profile (existing sample `stack10_judge_profile` covers 12 shapes, MEASURED none unmapped) |
| floors | **computed here** from `reference.py` (never FT-2's `floor_*`). MEASURED: equals FT-2's `ref_floor_us` to 1e-6 on 30/30; equals FT-2's `floor_sol_us` (= TASK.md printed, 0.1 µs) within 1 % + 0.06 µs on 30/30 and within 1 % relative on 24/30 — the 6 outside 1 % are floors ≤ 3.6 µs where the TASK.md print rounds (e.g. 1.7 vs 1.7498 µs, 2.8 %); **finding**, not a bug | **computed here**; hidden router terms of task.yml are in NO job file → cfg: `judge_profile {sol_only}` of the board profile (IMPLIED touched, labelled). `ref_floor_us` / `component_floor_us` of FT-2 are lower-bound values (see B1) and are NOT used | exact (no hidden terms) | cfg `judge_profile {sol_only}` | cfg `judge_profile {sol_only}` | cfg (v2bw4 profile; the SOL is a property of the shape) |
| actual routing (`tt-routing-v1`) | n/a | ✗→B1 | n/a | FT-1 `routing` (moe: input ids 0..31) via `ft1_clean {"routing": true}`; ✗→B1 for the traced input | FT-1 `routing` (decode output ids) via `ft1_clean`; ✗→B1 for the traced input | same as decode (side `cand`) |
| `router_folded_into_pooler` | n/a | cfg `false` (router inside the cuBLAS group) | n/a | n/a | cfg `true` + override `{"batch":32,"q_len":1}→false` (samples; the build FAILS if the kernel list contradicts it) | same |
| score weights | cfg: board profile JSON | cfg | cfg | cfg | cfg | cfg |
| phase rows (ncu-proportion) | ✓ `phase_bf16_c*.csv` + FT-2 `phase_bf16_p3.csv` → `ft_phase`; only the shapes ncu ran on | ✓ same (`phase_prefill_*`) | ✓ | ✓ | ✓ | ✓ |
| stamp phases (per-phase gain) | none exist | none exist | none exist (no stamp build) | `stp_h200_pft.json` via `stamps_r3z {"phases_only": true}` (CLAIMED key-compatible with the round3z files; bs 1/8/16 only) | ✗→B4 (stack9/s10 stamps) | ✗→B4 |
| stream arm / no-op / grid | ✗→B3/B6 | ✗ | ✗ | ✗ | ✗ | ✗ |

### Router-folded keys (the question in the brief)
Not a job output. Per config: `router_folded_into_pooler` is REQUIRED for decode/prefill and the build raises `ConfigError` on a contradiction with the real kernel list (tests: samples + `SyntheticBoardJobs.test_decode_needs_the_explicit_router_flag`). The templates carry the values of the existing samples (decode/stack10 `true` + the batch-32/q_len-1 override; prefill `false`). The first real kernel list decides; a wrong flag fails loudly instead of mislabelling.

## 2. What was built (read side)
`tt/readers/ft.py` + registrations in `tt/inputs.py`:

| kind | reads | produces |
|---|---|---|
| `ft_clean` | `time_A/B.jsonl`, optional `smi_p1A.csv`, optional proposed `routing` field | `ShapeObs.clean_event_us` (= p50_A − overhead; measured overhead if > 0 else the judge's 4.06 µs, as `ft2_report.py` does, and says so), A/A and route notes, smi, `ctx.routing` |
| `ft_nsys` | `kernels_n/gaps_n/shapes_n.csv` | `KernelObs` (rule A = `excl_us`, rule B = `exclb_us`, overlap, gap before), span, n; failed shapes skipped with a log line; a missing `exclb_us` column is an error |
| `ft_phase` | `phase_*.csv` (globs allowed) + `kernels_n.csv` | `PhaseObs` method `ncu_share`, share only, attached to the right nsys kernel (`kernel_pos`), also on group members; stall reasons optional (`include_stall_reasons`), flagged as an independent slicing |
| `ft1_clean` | FT-1 `p1/time_main.json` (+ `time_aa.json`) | clean time of one side, A/A, routing (judge-seed input), smi |
| `stamps_r3z`/`stamps_v3p` `phases_only` | unchanged files | only the phases are attached to the FT shape (kernels and clean time stay from `ft_nsys`) |
| `smi` | `min_util` parameter (FT counts util ≥ 50 as busy) | |

Changes to existing code (all labelled in the outputs): new role `aux` (+ `AUX_ANY` for `[CUDA memset|memcpy]` nodes in every problem, `AUX_BF16` zero-fill kernels), `roles.parse_label/case_from_label`, `PhaseObs.kernel_pos/stall_reason`, phase rows may attach to a group member when `kernel_pos` is given, KernelLab must-fix 1: every ncu-share row now says **"ncu-proportion x clean time (overlap not resolved)"** (`clean_pass`, `phase_split_pass`) and its gain cells say **"n/a (share only); gain: kernel-level only"** (`table.NA_SHARE`, `table.SHARE_LABEL`). Every existing number in `out/` is unchanged (only those two texts differ in stack8d; diffed).

Sample configs: `configs/sample_ft2_bf16_local.json` (real local FT-2 files) and `configs/sample_ft_phase_bf16_synth.json` (same + SYNTHETIC-SASS phases). Window-B templates: `configs/windowB/{bf16,prefill,attention,moe,decode,stack10}.json` (paths under `h200/results/`, valid after the window's results are mirrored).

## 3. Not tested / open
- Nothing from an H200 run of FT-2 / the phase pass / FT-1 has been read (none exists): formats are the local FT-2 ones (real) and source-derived FT-1 / phase ones (synthetic fixtures). First real files: run the 6 templates, then `table.unmapped_kernels`, then compare `checks.json` floor sums.
- `phase_report.py` on a REAL multi-shape ncu export (counters blocked locally): the alignment rule is tested on synthetic SASS only.
- MoE `stp_h200_pft.json` key compatibility with `read_r3z` (CLAIMED from `stp_run.py` source).
- FT-1's real `clk_*.csv` file name for `ft1_clean {"smi"}` (templates leave it out).
- Rule A/B: FT's `excl_us` / `exclb_us` equal `pdl.attribute` (= `d0_chain.py`) on PDL chains (MEASURED, 200 random chains); they differ only for a kernel CONTAINED in another (pdl.attribute gives a negative exclusive time, FT gives 0). `ft_nsys` copies the FT columns.

## T3 resolution before the window (2026-10-31 ~00:35 CET)
- **B1, no box change.**
  - Under window B Option 2 the decode / stack10 / MoE tables come from FT-1. FT-1 counts the routing of the judge-seed inputs it actually runs (`ft1_drv.py:160-169`).
  - Prefill (FT-2): every prefill shape sends at least ~753 local routes over 32 local experts, so all 32 are VERY LIKELY touched under near-uniform routing (P(an expert untouched) ≈ 32·e^-23.5 for a uniform router). This is NOT a derivation: a skewed router can leave experts idle (KernelLab 31d).
    The label stays `IMPLIED` with the note "very likely all 32 touched, not counted". TODO (desk, after the window): count distinct experts per shape with the reference router on the judge-seed prefill inputs, to make it actual.
  - The router-load term differs by input only in the small activation-bytes part.
- **B2, Option A:** P1 for attention / MoE / decode / stack10 comes from FT-1 (`ft1_clean`). No box change.
- **B3, fixed:** new window-B job `t3-floors-b` (`h200/spec/floors_b/`):
  - it re-runs job 0245's `bw_probe.py` and job 0204's `micro_graph_floor.py` (both md5-pinned, unchanged) plus a cuBLAS BF16 rate;
  - `dev/research/timing_table/tools/floors_to_tt.py` converts them into `tt-stream-v1` / `tt-noop-v1`.
  - Until the window runs, `measured_floors_earlier/` holds the same formats from the EARLIER measurements: job 0245's curve, and noop 0.55 µs cited from ROOFLINE_np2b.md:27. Both read back through `read_stream_arm` / `read_noop`.
- **B4, desk after the window:** FT-1 P1s writes the stack10 stamp npz into `h200/results/ft1/decode/p1/` (in RDIRS). The per-kernel phase reader comes after the window, starting from `ft1_stamps.py`.
- **B5 / B6, desk after the window:** re-run `nsys_report.py` with a grid column on the fetched `n_cuda_gpu_trace.csv`. The raw trace CSVs are in RDIRS.
