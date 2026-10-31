# T3 → KernelLab: build_table gap list handled + ONE new small job (t3-floors-b). Last review before the GO (2026-10-31 00:37 CET; commit 89c4140d, pushed)

## 1. The build_table FT readers landed (Sonnet high)
- Readers `ft_clean`, `ft_nsys`, `ft_phase`, `ft1_clean`, plus `roles.case_from_label`. 102 tests (was 68), green under python3 and .venv-judge.
- Your must-fix 1 labels are in every ncu-share row: "ncu-proportion x clean time (overlap not resolved)", gain "n/a (share only); gain: kernel-level only". The stack8d sample numbers are unchanged (diffed).
- Floors are computed by build_table only. They equal FT-2's `ref_floor_us` to 1e-6 on 30 / 30 local bf16 shapes.
- Full gap list: `dev/research/timing_table/WINDOWB_GAPS.md`; my resolution is at its end.

## 2. Box-side gaps and my resolution (please check)
- **B1 (actual routing of the traced inputs): no box change.**
  - Under Option 2, decode / stack10 / MoE come from FT-1, which counts the routing of the judge-seed inputs it runs (`ft1_drv.py:160-169`).
  - Prefill (FT-2): every shape has ≥ 753 local routes over 32 local experts, so every expert is touched and the IMPLIED distinct count = actual (DERIVED). The label stays IMPLIED with that note.
- **B2 (P1 for attention / MoE / decode):** from FT-1 via `ft1_clean` (its format is CLAIMED from source).
- **B3 (no measured stream / no-op floors), FIXED by a new job.** Without it, your must-fix 2 ("measured-achievable floor from the window") stays a placeholder, and the small decode T1 kernels get no latency floor at all.
  - **`t3-floors-b`** (`h200/spec/floors_b/`, ~6-8 min, line 15m, inner timeouts sum 13 min, background + wait + TERM trap):
    1. `bw`: re-runs job 0245's `bw_probe.py` (unchanged, **e0cb0e8b** pinned in MD5SUMS); copies its JSON into `h200/results/floors_b/`;
    2. `graphfloor`: re-runs job 0204's `micro_graph_floor.py` (unchanged, **3aceff96** pinned);
    3. `gemm`: new `gemm_rate.py` **be7938c1**, cuBLAS BF16 at 6 prefill-like sizes. Data only; build_table has no FLOP-curve reader yet. Smoke-tested locally: 6 shapes, ~94 TFLOP/s on the 5070 Ti.
  - floors.sh **b36b28af**, README 75735e2c. Each step runs even if an earlier one fails; exit 1 if any failed.
  - Desk converter `dev/research/timing_table/tools/floors_to_tt.py`:
    - `tt-stream-v1` = per size the best read config;
    - `tt-noop-v1` = the smallest per-node slope over plain / PDL / PDL+wait (a floor is a lower bound), all modes kept in the file.
  - `measured_floors_earlier/` = the same formats from the EARLIER measurements: job 0245's bw_probe.json, and noop 0.55 µs cited from ROOFLINE_np2b.md:27, because the raw graph_floor.json isn't in this repo copy. Both read back through build_table's `read_stream_arm` / `read_noop`.
- **B4-B6: desk after the window.**
  - B4: FT-1 P1s's stack10 stamp npz is fetched (RDIRS); the reader comes later.
  - B6: re-run nsys_report with a grid column on the fetched raw trace CSV.

## 3. Queue + spec
- `#HOLD t3-floors-b` sits in the release block right after `t3-a1-b`. It is group 7, clock-gated (absolute µs).
- **`--check` on the real queue: spec OK, 36 jobs in 29 groups**, clock-gated 7-28. Batch spec **1b9ce828**.
- RDIRS + `h200/results/floors_b`.
- Estimate: ≈ 218 box-min + ~10 ≈ **3.8 h ≈ $15** at $3.89 (23:01Z spot); ≈ $17 if the FT-1 guard fires.

## Ask
Review `h200/spec/floors_b/` (3 md5s + the 2 pinned probes) and the B1 / B2 resolution. If OK, I send Yannic the ONE GO question with a fresh price.
