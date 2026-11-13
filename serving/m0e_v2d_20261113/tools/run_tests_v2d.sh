#!/usr/bin/env bash
# Stage 1 (serving/tools/STAGES.md) of the v2d patch in one command, run from a PRIVATE COPY of every repo path the tests
# read (never in place: the tests write tests/out/ and edit csrc files of their tree temporarily).
#   SGL_REPO=<git repo with 297e54fd> LINT_BIN=<bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7> \
#     bash serving/m0e_v2d_20261113/tools/run_tests_v2d.sh <empty work dir> <empty log dir>
# Port of serving/m0e_v2c_20261111/tools/run_tests_v2c.sh; V2D: the v2d packet and its pins, v2c's patch and tree md5s in
# the copy (the M1b byte comparison, the v2c tree), v2's and v2b's patches (the negative controls), and two GPU suites
# (M4, via dev/gpurun and its GPU lock; the other suites hide CUDA). Suites, in order:
#   copy                  the private copy; the v2d and rebase packets' MD5SUMS verify there
#   patch_md5             patch.diff is the v2d bytes (and its size)
#   ref_patch_md5         the rebase packet's patch.diff is 79ee7d9d
#   check_patch_selftest  serving/tools/check_patch.py --selftest
#   check_patch           serving/tools/check_patch.py patch.diff (CLEAN)
#   make_tree             tests/make_tree.sh: full 297e54fd archive, strict git apply, the 14 files, then evidence/tree_v2d.md5
#   make_tree_ref         the same for 79ee7d9d (the rebase packet's make_tree.sh and evidence/tree_m0e.md5)
#   make_tree_v2c         the same for v2c (its patch and evidence/tree_v2c.md5): the M4 positive control's tree
#   fixtures_cpu          tests/fixtures_cpu.py on the v2d tree (all fixtures, no --quick)
#   dryrun_probe_cpu      tests/dryrun_probe_cpu.py on the v2d tree
#   schema_vs_dryrun      tests/schema_vs_dryrun.py (reads the dry run's record)
#   compiled_input        tools/prove_compiled_input.py 79ee7d9d tree vs v2d tree (with g++ -E token streams); the result
#                         must equal this packet's evidence/compiled_input_rebase_vs_v2d.json (tree paths aside)
#   prove_device_code     tests/prove_device_code.py --tree <v2d> --ref-tree <79ee7d9d>
#   lint                  tools/lint_v2.sh on the v2d tree (SGLang's pre-commit linters at their pinned versions)
#   m4_replay_v2d         tests/replay_alloc_gpu.py --expect v2d --prewarm-blas on the v2d tree (local GPU): reserved minus
#                         allocated under 64 MiB after 4 real-shape layers, allocated delta = tensor arithmetic
#   m4_replay_v2c         the same replay --expect v2c on the v2c tree: the positive control (700-850 MiB stranded)
#   companion_cpu         tools/companion_cpu.sh: the CPU companion (72 cases, seven files) on the v2d tree with this packet's
#                         port (tests/companion/test: ev4's, plus the scratch stub in test_admission._stubs), in the judge
#                         image as ev4 ran it (docker, --network none, CUDA hidden): 72 passed
#   companion_cpu_v2c     ev4's unchanged companion (serving/m0e_20261112_ev4/companion/test) on the v2c tree: 72 passed
# A suite passes only if its command exits 0 AND its log has its pass line. Exit 0 only if all 18 passed.
set -uo pipefail
W="$1"; LOG="$2"
SRC="$(cd "$(dirname "$0")/../../.." && pwd)"
PATCH_MD5=11cb23e8d49abd6c166fbf2f553a08b0
REF_MD5=79ee7d9d931d8658f699fa49fed5a5e9
MIN_FIXTURES=117
[[ -d "$W" && -z "$(ls -A "$W")" ]] || { echo "want an existing empty work dir: $W" >&2; exit 2; }
mkdir -p "$LOG"; [[ -z "$(ls -A "$LOG")" ]] || { echo "want an empty log dir: $LOG" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo with 297e54fd}"; : "${LINT_BIN:?set LINT_BIN}"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
date -u > "$LOG/started_utc.txt"
R="$W/repo"; V="$R/serving/m0e_v2d_20261113"; RB="$R/serving/m0e_rebase_297e54fd_20261110"
PY="${PY:-$R/.venv-judge/bin/python}"
FAILED=0
suite() {  # NAME PASS_REGEX CMD...: run CMD (log NAME.log), then require rc 0 and one line matching PASS_REGEX
  local name="$1" pass="$2" rc marker
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if python3 -I -c 'import re, sys; sys.exit(0 if re.search(sys.argv[1], open(sys.argv[2], errors="replace").read(), re.M) else 1)' \
      "$pass" "$LOG/$name.log"; then marker=yes; else marker=no; fi
  if [[ $rc == 0 && $marker == yes ]]; then
    echo "$name rc=$rc pass_line=$marker PASS" | tee -a "$LOG/SUMMARY.txt"
  else
    echo "$name rc=$rc pass_line=$marker FAIL" | tee -a "$LOG/SUMMARY.txt"
    FAILED=1
  fi
}
PATHS=(serving/tools/check_patch.py serving/m0e_v2d_20261113 serving/m0e_v2c_20261111/patch.diff serving/m0e_v2c_20261111/evidence/tree_v2c.md5
       serving/m0e_20261112_ev4/companion serving/m0e_20261112_ev4/MD5SUMS_ev1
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
    && find "$R/serving/m0e_v2d_20261113/tests/out" -mindepth 1 -delete \
    && (cd "$V" && md5sum -c --quiet MD5SUMS) && (cd "$RB" && md5sum -c --quiet MD5SUMS) \
    && (cd "$R/serving/m0e_20261112_ev4" && grep '  companion/' MD5SUMS_ev1 | md5sum -c --quiet) \
    && (cd "$R/problems/moe_w4a16/pubbase_20261102/keell" && md5sum -c --quiet --ignore-missing MD5SUMS) \
    && md5sum "$V/tools/run_tests_v2d.sh" "$SRC/serving/m0e_v2d_20261113/tools/run_tests_v2d.sh" && echo COPY_OK
}
suite copy '^COPY_OK$' copy
cd "$R"
"$PY" -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, torch.version.git_version, triton.__version__)' > "$LOG/python_env.txt" 2>&1
suite patch_md5 "^$PATCH_MD5 157274\$" bash -c "echo \$(md5sum < '$V/patch.diff' | cut -c1-32) \$(wc -c < '$V/patch.diff')"
suite ref_patch_md5 "^$REF_MD5\$" bash -c "md5sum < '$RB/patch.diff' | cut -c1-32"
suite check_patch_selftest '^selftest: PASS$' python3 -I serving/tools/check_patch.py --selftest
suite check_patch '^result +CLEAN$' python3 -I serving/tools/check_patch.py "$V/patch.diff"
TV="$W/tree_v2"; TR="$W/tree_ref"; mkdir -p "$TV" "$TR"
suite make_tree '^TREE_MD5_OK 14$' bash -c "bash '$V/tests/make_tree.sh' '$TV' '$V/patch.diff' && cd '$TV' && md5sum -c --quiet '$V/evidence/tree_v2d.md5' && echo TREE_MD5_OK \$(wc -l < '$V/evidence/tree_v2d.md5')"
suite make_tree_ref '^TREE_MD5_OK 14$' bash -c "bash '$RB/tests/make_tree.sh' '$TR' '$RB/patch.diff' && cd '$TR' && md5sum -c --quiet '$RB/evidence/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$RB/evidence/tree_m0e.md5')"
TC="$W/tree_v2c"; VC="$R/serving/m0e_v2c_20261111"; mkdir -p "$TC"
suite make_tree_v2c '^TREE_MD5_OK 14$' bash -c "bash '$V/tests/make_tree.sh' '$TC' '$VC/patch.diff' && cd '$TC' && md5sum -c --quiet '$VC/evidence/tree_v2c.md5' && echo TREE_MD5_OK \$(wc -l < '$VC/evidence/tree_v2c.md5')"
suite fixtures_cpu "^M0E_FIXTURES ([0-9]+)/\\1 OK" bash -c "OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun '$PY' -I -B '$V/tests/fixtures_cpu.py' --tree '$TV' --patch '$V/patch.diff' && python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1]))[\"results\"]; sys.exit(0 if len(r) >= int(sys.argv[2]) and all(ok for _, ok, _ in r) else 1)' '$V/tests/out/fixtures_cpu.json' $MIN_FIXTURES"
cp "$V/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
suite dryrun_probe_cpu '^DRYRUN OK: ' env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun "$PY" -I -B "$V/tests/dryrun_probe_cpu.py" --tree "$TV"
cp "$V/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
suite schema_vs_dryrun '^M0E_SCHEMA_VS_DRYRUN 8/8 OK$' python3 -I -B "$V/tests/schema_vs_dryrun.py"
suite compiled_input '^COMPILED_INPUT_OK$' bash -c "'$PY' -I -B '$V/tools/prove_compiled_input.py' '$TR' '$TV' '$LOG/compiled_input_rebase_vs_v2d.json' && python3 -I -c '
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
same = all(a[k] == b[k] for k in (\"equal\", \"a\", \"b\")) and a[\"equal\"] is True
print(\"EVIDENCE_RECORD_REPRODUCED\" if same else \"EVIDENCE_RECORD_DIFFERS\"); sys.exit(0 if same else 1)' '$LOG/compiled_input_rebase_vs_v2d.json' '$V/evidence/compiled_input_rebase_vs_v2d.json' && echo COMPILED_INPUT_OK"
suite prove_device_code '^ "verdict": "IDENTICAL",$' env OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun "$PY" -I -B "$V/tests/prove_device_code.py" --tree "$TV" --ref-tree "$TR" --out "$LOG/device_code_proof.json"
suite lint '^LINT PASS$' bash "$V/tools/lint_v2.sh" "$TV" "$LOG/lint"
suite m4_replay_v2d '^REPLAY v2d prewarm_blas=True PASS: 4/4 fast' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$TV" --out "$LOG/m4_replay_v2d.json" --layers 4 --expect v2d --prewarm-blas
suite m4_replay_v2c '^REPLAY v2c prewarm_blas=True PASS: 4/4 fast' env -u CUDA_VISIBLE_DEVICES OKC_MEM=8G dev/gpurun "$PY" -I -B "$V/tests/replay_alloc_gpu.py" --tree "$TC" --out "$LOG/m4_replay_v2c.json" --layers 4 --expect v2c --prewarm-blas
mkdir -p "$W/comp_v2d" "$W/comp_v2c"
suite companion_cpu '^COMPANION_CPU PASS expect=pass: 72 passed of 72' bash "$V/tools/companion_cpu.sh" "$TV" "$V/tests/companion" "$W/comp_v2d" "$LOG/companion_cpu"
suite companion_cpu_v2c '^COMPANION_CPU PASS expect=pass: 72 passed of 72' bash "$V/tools/companion_cpu.sh" "$TC" "$R/serving/m0e_20261112_ev4/companion" "$W/comp_v2c" "$LOG/companion_cpu_v2c"
n=$(wc -l < "$LOG/SUMMARY.txt")
[[ $n == 18 ]] || { echo "only $n of 18 suites recorded" | tee -a "$LOG/SUMMARY.txt"; FAILED=1; }
date -u > "$LOG/finished_utc.txt"
if ((FAILED)); then echo "STAGE1_SUITES FAIL" | tee -a "$LOG/SUMMARY.txt"; exit 1; fi
echo "STAGE1_SUITES PASS (18 of 18)" | tee -a "$LOG/SUMMARY.txt"
exit 0
