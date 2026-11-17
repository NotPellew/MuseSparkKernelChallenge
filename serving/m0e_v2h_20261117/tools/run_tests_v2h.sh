#!/usr/bin/env bash
# Stage 1 (serving/tools/STAGES.md) of the v2g patch in one command, run from a PRIVATE COPY of every repo path the tests
# read (never in place: the tests write tests/out/ and edit csrc files of their tree temporarily).
#   SGL_REPO=<git repo with 297e54fd> LINT_BIN=<bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7> \
#     taskset -c 6,7,14,15 nice -n 19 ionice -c 3 bash serving/m0e_v2h_20261117/tools/run_tests_v2g.sh <empty work dir> <empty log dir>
# Port of serving/m0e_v2e_20261114/tools/run_tests_v2e.sh: every v2e suite on the v2g tree (DECISION_fable.md 3.4 T5),
# plus T1, T2, T3, T4 (report), T7 and the identity / invariant checks. Needs this PC's GPU through dev/gpurun and docker
# with the release image by digest. T6 (the tiny model, stage 2a) runs separately (tools/tiny_t6.sh). Suites, in order:
#   copy, patch_md5, ref_patch_md5, check_patch_selftest, check_patch (CLEAN)
#   make_tree (v2g, 18 files, evidence/tree_v2h.md5), make_tree_ref (79ee7d9d), make_tree_v2e (v2e's make_tree.sh and
#       evidence/tree_v2e.md5: T5's and the companion control's reference), make_tree_v2d, make_tree_v2c
#   fixtures_cpu, dryrun_probe_cpu, schema_vs_dryrun, compiled_input (= evidence/compiled_input_rebase_vs_v2g.json),
#   prove_device_code, lint (18 files), regroup_cpu, node_image_cpu, finalize_gpu, node_image_gpu,
#   m4_replay_v2e (v2e's criterion on the v2g tree: the MoE package is v2e's), m4_replay_v2c (positive control),
#   companion_cpu (v2e's port on the v2g tree), companion_cpu_v2e (v2e's port on the v2e tree)       [v2e's 23]
#   identity_cpu      T5 identity (15 v2e files, the helpers = main 48e35583's bytes, environ) and I1, I2, I3-I5, I7, I9 (8)
#   rows_cpu          T1 the helpers under a W-rank lockstep group, with 5 planted defects (9)
#   sumorder_cpu      T4 report only (BF16 sum order of 8 sparse partials)
#   forward_tp_image  T2 the patched forward on 8 lockstep ranks, the gate's truth table, _row_shard_gemm's flag handling
#                     (both policy fields, REVIEW_sol.md F1), the startup line (release image, 11)
#   gemm_shard_image  T3 _row_shard_gemm on all 8 shards against the replicated rows, 25 buckets x 2 GEMMs, and its two
#                     controls (DECISION_fable_t3.md 6; release image, local GPU, 5)
#   gemm_capture_image T3c the same under torch and breakable CUDA-graph capture and replay, and its control (7)
#   capture_image     T7 capture and replay in a real BreakableCUDAGraphCapture, graph pool at 16,384 (release image, GPU, 5)
# A suite passes only if its command exits 0 AND its log has its pass line. Exit 0 only if all 31 passed.
set -uo pipefail
W="$1"; LOG="$2"
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
PATCH_MD5=82774ca3a1e9c31c7f0463a95825a1fb
PATCH_SIZE=192283
REF_MD5=79ee7d9d931d8658f699fa49fed5a5e9
MIN_FIXTURES=117
[[ -d "$W" && -z "$(ls -A "$W")" ]] || { echo "want an existing empty work dir: $W" >&2; exit 2; }
mkdir -p "$LOG"; [[ -z "$(ls -A "$LOG")" ]] || { echo "want an empty log dir: $LOG" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo with 297e54fd}"; : "${LINT_BIN:?set LINT_BIN}"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
LOG="$(cd "$LOG" && pwd)"; W="$(cd "$W" && pwd)"
date -u > "$LOG/started_utc.txt"
R="$W/repo"; V="$R/serving/m0e_v2h_20261117"; VE="$R/serving/m0e_v2e_20261114"; VD="$R/serving/m0e_v2d_20261113"
RB="$R/serving/m0e_rebase_297e54fd_20261110"
PY="${PY:-$R/.venv-judge/bin/python}"
FAILED=0
suite() {  # NAME PASS_REGEX CMD...: run CMD (log NAME.log), then require rc 0 and one line matching PASS_REGEX
  local name="$1" pass="$2" rc marker
  shift 2
  if [[ " ${V2H_SKIP_GPU_SUITES:-} " == *" $name "* ]]; then
    echo "NOT RUN: prior attempt hit GPU OOM with an unrelated model resident; counts as FAIL" > "$LOG/$name.log"
    rc=125
  else
    "$@" > "$LOG/$name.log" 2>&1
    rc=$?
  fi
  if python3 -I -c 'import re, sys; sys.exit(0 if re.search(sys.argv[1], open(sys.argv[2], errors="replace").read(), re.M) else 1)' \
      "$pass" "$LOG/$name.log"; then marker=yes; else marker=no; fi
  if [[ $rc == 0 && $marker == yes ]]; then
    echo "$name rc=$rc pass_line=$marker PASS" | tee -a "$LOG/SUMMARY.txt"
  else
    echo "$name rc=$rc pass_line=$marker FAIL" | tee -a "$LOG/SUMMARY.txt"
    FAILED=1
  fi
}
PATHS=(serving/m0e_v2g_20261116 serving/tools/check_patch.py serving/m0e_v2h_20261117 serving/m0e_v2e_20261114 serving/m0e_v2d_20261113
       serving/m0e_v2c_20261111/patch.diff serving/m0e_v2c_20261111/evidence/tree_v2c.md5
       serving/m0e_v2_20261111/patch.diff serving/m0e_v2b_20261111/patch.diff serving/m0e_rebase_297e54fd_20261110
       serving/m0e_reshape_20261109_v4 serving/m0e_reshape_20261109_v3 serving/m0e_reshape_20261109_v2
       serving/m0e_20261109_v16 serving/m0e_20261110_v22 serving/release_m0d_20261104/patch.diff
       serving/m0_20261104_gate/box serving/m0_20261104_realprobe/box
       h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json
       problems/moe_w4a16/pubbase_20261102/keell/NOTICE problems/moe_w4a16/pubbase_20261102/keell/LICENSE
       problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py problems/moe_w4a16/pubbase_20261102/keell/MD5SUMS
       dev/gpurun dev/gpu_shared_lock.sh)
copy() {
  mkdir -p "$R" && (cd "$SRC" && cp -a --parents "${PATHS[@]}" "$R/") && ln -s "$SRC/.venv-judge" "$R/.venv-judge" \
    && mkdir -p "$V/tests/out" "$VE/tests/out" "$VD/tests/out" \
    && find "$V/tests/out" "$VE/tests/out" "$VD/tests/out" -mindepth 1 -delete \
    && (cd "$V" && md5sum -c --quiet MD5SUMS) && (cd "$VE" && md5sum -c --quiet MD5SUMS) && (cd "$VD" && md5sum -c --quiet MD5SUMS) \
    && (cd "$RB" && md5sum -c --quiet MD5SUMS) \
    && (cd "$R/problems/moe_w4a16/pubbase_20261102/keell" && md5sum -c --quiet --ignore-missing MD5SUMS) \
    && md5sum "$V/tools/run_tests_v2h.sh" "$SRC/serving/m0e_v2h_20261117/tools/run_tests_v2h.sh" && echo COPY_OK
}
suite copy '^COPY_OK$' copy
python3 -I "$V/tools/adapt_source.py" "$R" || exit 2
cd "$R"
"$PY" -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, torch.version.git_version, triton.__version__)' > "$LOG/python_env.txt" 2>&1
suite patch_md5 "^$PATCH_MD5 $PATCH_SIZE\$" bash -c "echo \$(md5sum < '$V/patch.diff' | cut -c1-32) \$(wc -c < '$V/patch.diff')"
suite ref_patch_md5 "^$REF_MD5\$" bash -c "md5sum < '$RB/patch.diff' | cut -c1-32"
suite check_patch_selftest '^selftest: PASS$' python3 -I serving/tools/check_patch.py --selftest
suite check_patch '^result +CLEAN$' python3 -I serving/tools/check_patch.py "$V/patch.diff"
TV="$W/tree_v2g"; TR="$W/tree_ref"; TE="$W/tree_v2e"; TD="$W/tree_v2d"; TC="$W/tree_v2c"; mkdir -p "$TV" "$TR" "$TE" "$TD" "$TC"
suite make_tree '^TREE_MD5_OK 19$' bash -c "bash '$V/tests/make_tree.sh' '$TV' '$V/patch.diff' && cd '$TV' && md5sum -c --quiet '$V/evidence/tree_v2h.md5' && echo TREE_MD5_OK \$(wc -l < '$V/evidence/tree_v2h.md5')"
suite make_tree_ref '^TREE_MD5_OK 14$' bash -c "bash '$RB/tests/make_tree.sh' '$TR' '$RB/patch.diff' && cd '$TR' && md5sum -c --quiet '$RB/evidence/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$RB/evidence/tree_m0e.md5')"
suite make_tree_v2e '^TREE_MD5_OK 17$' bash -c "bash '$VE/tests/make_tree.sh' '$TE' '$VE/patch.diff' && cd '$TE' && md5sum -c --quiet '$VE/evidence/tree_v2e.md5' && echo TREE_MD5_OK \$(wc -l < '$VE/evidence/tree_v2e.md5')"
suite make_tree_v2d '^TREE_MD5_OK 14$' bash -c "bash '$VD/tests/make_tree.sh' '$TD' '$VD/patch.diff' && cd '$TD' && md5sum -c --quiet '$VD/evidence/tree_v2d.md5' && echo TREE_MD5_OK \$(wc -l < '$VD/evidence/tree_v2d.md5')"
VC="$R/serving/m0e_v2c_20261111"
suite make_tree_v2c '^TREE_MD5_OK 14$' bash -c "bash '$VD/tests/make_tree.sh' '$TC' '$VC/patch.diff' && cd '$TC' && md5sum -c --quiet '$VC/evidence/tree_v2c.md5' && echo TREE_MD5_OK \$(wc -l < '$VC/evidence/tree_v2c.md5')"
suite fixtures_cpu "^M0E_FIXTURES ([0-9]+)/\\1 OK" bash -c "OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun '$PY' -I -B '$V/tests/fixtures_cpu.py' --tree '$TV' --patch '$V/patch.diff' && python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1]))[\"results\"]; sys.exit(0 if len(r) >= int(sys.argv[2]) and all(ok for _, ok, _ in r) else 1)' '$V/tests/out/fixtures_cpu.json' $MIN_FIXTURES"
cp "$V/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
suite dryrun_probe_cpu '^DRYRUN OK: ' env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun "$PY" -I -B "$V/tests/dryrun_probe_cpu.py" --tree "$TV"
cp "$V/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
suite schema_vs_dryrun '^M0E_SCHEMA_VS_DRYRUN 8/8 OK$' python3 -I -B "$V/tests/schema_vs_dryrun.py"
suite compiled_input '^COMPILED_INPUT_OK$' bash -c "'$PY' -I -B '$V/tools/prove_compiled_input.py' '$TR' '$TV' '$LOG/compiled_input_rebase_vs_v2g.json' && python3 -I -c '
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
same = all(a[k] == b[k] for k in (\"equal\", \"a\", \"b\")) and a[\"equal\"] is True
print(\"EVIDENCE_RECORD_REPRODUCED\" if same else \"EVIDENCE_RECORD_DIFFERS\"); sys.exit(0 if same else 1)' '$LOG/compiled_input_rebase_vs_v2g.json' '$V/evidence/compiled_input_rebase_vs_v2g.json' && echo COMPILED_INPUT_OK"
suite prove_device_code '^ "verdict": "IDENTICAL",$' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/prove_device_code.py" --tree "$TV" --ref-tree "$TR" --out "$LOG/device_code_proof.json"
suite lint '^LINT PASS$' bash "$V/tools/lint_v2.sh" "$TV" "$LOG/lint"
suite regroup_cpu '^REGROUP_CPU 40/40 OK' env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$V/tests/regroup_cpu.py" --tree "$TV" --ref-tree "$TD" --out "$LOG/regroup_cpu.json"
mkdir -p "$W/node_cpu" "$W/node_gpu" "$W/comp_v2g" "$W/comp_v2e" "$W/t2" "$W/t3" "$W/t3c" "$W/t7"
suite node_image_cpu '^NODE_IMAGE_CPU 13/13 OK' bash "$V/tools/node_image.sh" "$TV" "$W/node_cpu" "$LOG/node_image_cpu" cpu
suite finalize_gpu '^FINALIZE_GPU 7/7 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/finalize_gpu.py" --tree "$TV" --out "$LOG/finalize_gpu.json"
suite node_image_gpu '^NODE_IMAGE_GPU 5/5 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=2G dev/gpurun bash "$V/tools/node_image.sh" "$TV" "$W/node_gpu" "$LOG/node_image_gpu" gpu
suite m4_replay_v2e '^REPLAY v2e prewarm_blas=True PASS: 4/4 fast' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$TV" --out "$LOG/m4_replay_v2e.json" --layers 4 --expect v2e --prewarm-blas
suite m4_replay_v2c '^REPLAY v2c prewarm_blas=True PASS: 4/4 fast' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$TC" --out "$LOG/m4_replay_v2c.json" --layers 4 --expect v2c --prewarm-blas
suite companion_cpu '^COMPANION_CPU PASS expect=pass: 72 passed of 72' bash "$V/tools/companion_cpu.sh" "$TV" "$V/tests/companion" "$W/comp_v2g" "$LOG/companion_cpu"
suite companion_cpu_v2e '^COMPANION_CPU PASS expect=pass: 72 passed of 72' bash "$V/tools/companion_cpu.sh" "$TE" "$VE/tests/companion" "$W/comp_v2e" "$LOG/companion_cpu_v2e"
# V2G
suite identity_cpu '^IDENTITY_CPU 8/8 OK' python3 -I -B "$V/tests/identity_cpu.py" --tree "$TV" --v2e-tree "$TE" \
  --base-ln "$TR/python/sglang/srt/layers/layernorm_sp.py" --main-ln "$V/evidence/main_48e35583_layernorm_sp.py" --v2e-md5 "$VE/evidence/tree_v2e.md5" \
  --patch "$V/patch.diff" --out "$LOG/identity_cpu.json"
suite rows_cpu '^ROWS_CPU 9/9 OK' env OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/rows_cpu.py" --tree "$TV" --out "$LOG/rows_cpu.json"
suite sumorder_cpu '^SUMORDER_CPU REPORT ' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/sumorder_cpu.py" --out "$LOG/sumorder_cpu.json"
suite forward_tp_image '^FORWARD_TP_IMAGE 11/11 OK' bash "$V/tools/image_run.sh" "$TV" "$W/t2" "$LOG/forward_tp_image" cpu forward_tp_image.py
suite gemm_shard_image '^GEMM_SHARD_IMAGE 5/5 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$TV" "$W/t3" "$LOG/gemm_shard_image" gpu gemm_shard_image.py
suite gemm_capture_image '^GEMM_CAPTURE_IMAGE 7/7 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$TV" "$W/t3c" "$LOG/gemm_capture_image" gpu gemm_capture_image.py
suite capture_image '^CAPTURE_IMAGE 5/5 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$TV" "$W/t7" "$LOG/capture_image" gpu capture_image.py
mkdir -p "$W/l3_image"
suite l3_gates_cpu '^L3_GATES_CPU PASS$' python3 -I -B "$V/tests/l3_gates_cpu.py" --tree "$TV" --v2g-manifest "$R/serving/m0e_v2g_20261116/evidence/tree_v2g.md5"
suite l3_projection_image '^L3_PROJECTION_IMAGE 3/3 OK' env -u CUDA_VISIBLE_DEVICES OKC_MEM=4G dev/gpurun bash "$V/tools/image_run.sh" "$TV" "$W/l3_image" "$LOG/l3_projection_image" gpu l3_projection_image.py
n=$(wc -l < "$LOG/SUMMARY.txt")
[[ $n == 33 ]] || { echo "only $n of 33 suites recorded" | tee -a "$LOG/SUMMARY.txt"; FAILED=1; }
date -u > "$LOG/finished_utc.txt"
if ((FAILED)); then echo "STAGE1_SUITES FAIL" | tee -a "$LOG/SUMMARY.txt"; exit 1; fi
echo "STAGE1_SUITES PASS (33 of 33)" | tee -a "$LOG/SUMMARY.txt"
exit 0
