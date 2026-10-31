#!/usr/bin/env bash
# Re-creates everything in dev/research/windowB_results_2026-10-31/ from the fetched h200/results (desk only; repo root).
# ORDER MATTERS: gates.py reads the UNMARKED shape_totals, mark_p4.py then withholds the INVALID prefill P1 numbers (it asserts on a second run);
# ft1_phase_split.py must run before ft1_stamp_phases.py (the stamp tool reads the cand P2 split for kernel_clean_us); finalize.py runs last (final/ + MANIFEST).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
R=dev/research/windowB_results_2026-10-31
python3 dev/research/timing_table/tools/ft1_phase_split.py --res h200/results/ft1 --problems decode,moe,attn --force | tee $R/logs/ft1_phase_split.log
.venv-judge/bin/python dev/research/timing_table/tools/ft1_stamp_phases.py --res h200/results/ft1 | tee $R/logs/ft1_stamp_phases.log
python3 dev/research/timing_table/tools/floors_to_tt.py --dir h200/results/floors_b | tee $R/logs/floors_to_tt.log
rm -rf $R/out_floorsA $R/out_floorsB $R/out_final $R/configs $R/final
python3 $R/tools/make_configs.py > /dev/null
python3 $R/tools/run_all.py | tee $R/logs/run_all.log
python3 $R/tools/gates.py
python3 $R/tools/gate_implied.py > $R/logs/gate_implied.log
python3 $R/tools/mark_p4.py
python3 $R/tools/prefill_dropped_share.py
python3 $R/tools/floors_compare.py > /dev/null
TZ=UTC python3 $R/tools/floors_pass_split.py > /dev/null
python3 $R/tools/f1_perkernel.py && python3 $R/tools/f1_sums.py > /dev/null
python3 $R/tools/m1_readout.py > /dev/null
python3 $R/tools/a1_readout.py > /dev/null
python3 $R/tools/finalize.py
