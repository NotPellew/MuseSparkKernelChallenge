#!/usr/bin/env bash
# Record REAL pytest output (CPU only, CUDA hidden) in the launcher's exact layout, as fixture bases for
# tests/test_desk_companion.py. Run inside dev-job; writes only under $TMPDIR and OUT.
#   bash serving/m0e_companion_20261109_v2/tests/record_real_pytest.sh <python with pytest and torch> <OUT dir>
# The tree: the base files patch 8c74d628 touches with the patch applied (tests/make_tree.sh), a55ab7d5's
# python/sglang/test/ci (the GPU file imports ci_register), this packet's companion/test/ files (8 + test/pytest.ini).
# The companion's local stand-in runner (serving/m0e_reshape_20261109_v4_companion/tools/run_pytest_local.py) stubs every
# sglang module outside that tree. pytest runs from the tree root, as box/run_m0e.sh comp_stage runs it (-w "$TREE"):
#   gpu: the GPU file -> 141 cases, all skipped here (no CUDA);  cpu: GPU_RUN.md's CPU check -> 72 cases.
#   probe: a 8-case file with one failure and two skips, for the failure formats.
set -euo pipefail
umask 022   # evidence o+r, directories o+rx (dev-job's own umask is 077)
PY="$1"; OUT="$2"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RUNNER="$REPO/serving/m0e_reshape_20261109_v4_companion/tools/run_pytest_local.py"
[[ "$(md5sum < "$RUNNER" | cut -d' ' -f1)" == 716a22430828091ca0aac4292c293f2f ]] || { echo "runner md5 differs" >&2; exit 3; }
[[ -d "$OUT" && -z "$(ls -A "$OUT")" ]] || { echo "want an empty OUT dir" >&2; exit 2; }
T="$(mktemp -d "${TMPDIR:?}/rec_tree_XXXXXX")"
bash "$HERE/tests/make_tree.sh" "$T"
git -C "$REPO/serving/sglang" archive a55ab7d5 python/sglang/test/ci | tar -x -C "$T"
(cd "$HERE/companion" && find test -type f | LC_ALL=C sort) | while read -r f; do
  mkdir -p "$(dirname "$T/$f")"; cp "$HERE/companion/$f" "$T/$f"
done
(cd "$T" && md5sum -c --quiet "$HERE/manifest/companion_tests.md5")
mkdir -p "$T/test/registered/probe"
cat > "$T/test/registered/probe/test_probe.py" <<'PY'
import pytest


@pytest.fixture(scope="module", params=["lut", "prmt"])
def f(request):
    return request.param


@pytest.mark.parametrize("t", [1, 3])
def test_a(f, t):
    assert t > 0


def test_b(f):
    pytest.skip("the WGS kernel is sm_90a only")


def test_c(f):
    assert f != "prmt"
PY
export CUDA_VISIBLE_DEVICES=
cd "$T"
record() {  # NAME PATHS...: the launcher's comp_stage layout: <name>/{cap, exitcode, <name>.log, <name>_companion.xml}
  local n="$1" rc; shift
  mkdir -p "$OUT/$n"
  set +e
  "$PY" -I -B "$RUNNER" "$T" -v -p no:cacheprovider --junitxml="$OUT/$n/${n}_companion.xml" "$@" > "$OUT/$n/$n.raw" 2>&1
  rc=$?
  set -e
  # the stand-in runner appends its list of stubbed modules after pytest's output; the box log has none, so it is cut here
  printf '%s\n' "$(awk '/^\[local\] [0-9]+ sglang modules outside the tree were stubbed:$/ {exit} {print}' "$OUT/$n/$n.raw")" > "$OUT/$n/$n.log"
  echo "$rc" > "$OUT/$n/exitcode"
  echo "$n rc=$rc"
}
record gpu test/registered/kernels/ops/moe/test_muse_spark_wgs.py
record cpu test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py
record probe test/registered/probe/test_probe.py
"$PY" -c 'import sys, pytest; print("python", sys.version.split()[0], "pytest", pytest.__version__)' > "$OUT/env.txt"
rm -rf "$T"
