#!/usr/bin/env bash
# SGLang 297e54fd's pre-commit linters on the 18 patched files of a tree from tests/make_tree.sh (V2E: plus finalize.py,
# managers/scheduler.py and models/muse_spark.py; V2G: plus layers/layernorm_sp.py), run from the tree root
# so the tree's own configs apply (.pre-commit-config.yaml hook args, .isort.cfg, .codespellrc, python/pyproject.toml).
#   LINT_BIN=<bin dir with ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7> bash lint_v2.sh <tree> <log dir>
# Versions are the hooks' revs in 297e54fd's .pre-commit-config.yaml (checked below against the installed tools).
# Pass (exit 0) only if: ruff check (the hook's --select, without --fix), ruff format --check and isort --check-only all
# exit 0, and codespell reports exactly the three known `ue` hits in csrc/wgs_pipeline.cuh, which is compiled CUDA
# (renaming it, or an inline ignore comment, changes the compiled input; REPORT.md section 1, C4). clang-format's
# header-comment findings (Opus M4, not in v2's scope) are recorded, not judged.
set -uo pipefail
TREE="$(cd "$1" && pwd)"; LOG="$2"; mkdir -p "$LOG"
B="${LINT_BIN:?set LINT_BIN to the lint venv bin dir}"
cd "$TREE"
PKG=python/sglang/srt/layers/moe/muse_spark_wgs
PY_ALL="python/sglang/kernels/ops/communication/muse_spark_all_gather.py python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py
python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py $PKG/__init__.py $PKG/admission.py $PKG/build.py
$PKG/finalize.py $PKG/packing.py $PKG/runner.py $PKG/selftest.py python/sglang/srt/managers/scheduler.py
python/sglang/srt/models/muse_spark.py python/sglang/srt/layers/layernorm_sp.py"
PY_CHECK="$(echo $PY_ALL | tr ' ' '\n' | grep -v '/__init__\.py$')"   # the ruff hook excludes .*/__init__\.py
CU="$PKG/csrc/wgs_api.h $PKG/csrc/wgs_common.cuh $PKG/csrc/wgs_kernel.cuh $PKG/csrc/wgs_launch.cu $PKG/csrc/wgs_pipeline.cuh"
FAIL=0
{
  echo "ruff $("$B/ruff" --version) isort $("$B/isort" --version-number) codespell $("$B/codespell" --version) clang-format $("$B/clang-format" --version)"
  grep -nE 'rev: (v0\.15\.1|7\.0\.0|v2\.4\.1|v20\.1\.7)$' .pre-commit-config.yaml
} > "$LOG/versions.txt" 2>&1
grep -q 'ruff 0.15.1' "$LOG/versions.txt" && grep -q 'isort 7.0.0' "$LOG/versions.txt" && grep -q 'codespell 2.4.1' "$LOG/versions.txt" \
  && [[ $(grep -cE 'rev: ' "$LOG/versions.txt") == 4 ]] || { echo "lint versions do not match the hooks" | tee -a "$LOG/LINT_SUMMARY.txt"; FAIL=1; }
"$B/ruff" check --select=F401,F821,F823,UP037 $PY_CHECK > "$LOG/ruff_check.txt" 2>&1; rc=$?
echo "ruff_check rc=$rc" | tee -a "$LOG/LINT_SUMMARY.txt"; ((rc)) && FAIL=1
"$B/ruff" format --check --diff $PY_ALL > "$LOG/ruff_format.txt" 2>&1; rc=$?
echo "ruff_format rc=$rc" | tee -a "$LOG/LINT_SUMMARY.txt"; ((rc)) && FAIL=1
"$B/isort" --check-only --diff $PY_ALL > "$LOG/isort.txt" 2>&1; rc=$?
echo "isort rc=$rc" | tee -a "$LOG/LINT_SUMMARY.txt"; ((rc)) && FAIL=1
"$B/codespell" --config .codespellrc $PY_ALL $CU > "$LOG/codespell.txt" 2>&1; rc=$?
want="$PKG/csrc/wgs_pipeline.cuh:205: ue ==> use, due
$PKG/csrc/wgs_pipeline.cuh:206: ue ==> use, due
$PKG/csrc/wgs_pipeline.cuh:206: ue ==> use, due"
if [[ "$(cat "$LOG/codespell.txt")" == "$want" ]]; then cs=known_ue_only; else cs=OTHER; FAIL=1; fi
echo "codespell rc=$rc findings=$cs" | tee -a "$LOG/LINT_SUMMARY.txt"
"$B/clang-format" --style=file --dry-run $CU > "$LOG/clang_format.txt" 2>&1; rc=$?
echo "clang_format rc=$rc warnings=$(grep -c 'warning:' "$LOG/clang_format.txt") (recorded only)" | tee -a "$LOG/LINT_SUMMARY.txt"
if ((FAIL)); then echo "LINT FAIL" | tee -a "$LOG/LINT_SUMMARY.txt"; exit 1; fi
echo "LINT PASS" | tee -a "$LOG/LINT_SUMMARY.txt"
