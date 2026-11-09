#!/usr/bin/env bash
# Assemble the check tree (local verification only, not part of the proposal):
#   1. a55ab7d5's files that patch 8c74d628 touches, with the patch applied (v12 make_tree.sh);
#   2. a55ab7d5's CI collection code and configs: test/run_suite.py, python/sglang/test/ci/,
#      the three registry lint hooks, .pre-commit-config.yaml, .isort.cfg, .codespellrc, and the
#      whole test/registered/ suite (collection runs over every registered file, as in CI);
#   3. this directory's companion test files, at their SGLang paths (refuses to overwrite).
#   bash tools/assemble_tree.sh <empty dir>      (prints nothing on success)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$1"
PATCH="$REPO/serving/m0e_reshape_20261109_v4/patch.diff"
[ "$(md5sum < "$PATCH" | cut -d' ' -f1)" = 8c74d628c594bf6cc44854312005b360 ] \
  || { echo "patch.diff is not 8c74d628" >&2; exit 3; }
bash "$REPO/serving/m0e_20261105_v12/tests/make_tree.sh" "$OUT" "$PATCH"
git -C "$REPO/serving/sglang" archive a55ab7d5 \
  test/run_suite.py test/registered python/sglang/test/ci \
  scripts/lint/check_no_bare_pytest_main.py scripts/lint/check_registered_tests.py \
  scripts/lint/check_no_registered_tests_in_package.py \
  .pre-commit-config.yaml .isort.cfg .codespellrc | tar -x -C "$OUT"
cd "$HERE"
find test -type f -name '*.py' | sort | while read -r f; do
  [ ! -e "$OUT/$f" ] || { echo "would overwrite a55ab7d5 file: $f" >&2; exit 4; }
  install -D -m 0644 "$f" "$OUT/$f"
done
