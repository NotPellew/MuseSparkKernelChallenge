#!/bin/bash
# Run serially inside managed.sh with the base archive, scratch B tree and private lint tools.
set -euo pipefail
p=$(realpath "$(dirname "$0")/..")
s=${DEV_JOB_SCRATCH:?}
export V2I_STAGE_DIR=${V2I_STAGE_DIR:-g_final}
tree="$s/$V2I_STAGE_DIR/tree_v2g"
check() {
    local name="$1"
    shift
    dev-job slots
    free -g
    test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
    date -u "+%FT%TZ start $name"
    "$@" >"$p/evidence/$name.log" 2>&1
    date -u "+%FT%TZ pass $name"
}
# With a crowded local GPU, finish the independent gates on the pinned source
# first. The receipts below still require the full-capacity suite on this MD5.
mode=${1:-all}
case "$mode" in all|--smaller|--finish|--after-ancestor) ;; *) exit 2 ;; esac
check composition python3 -B "$p/tests/composition.py"
if [[ "$mode" == all || "$mode" == --finish ]]; then
    check final-stage python3 -I -B "$p/tests/stage1.py"
fi
# The full applied stage tree must match every frozen source pin.
python3 -B - "$p" "$tree" <<'PY'
from pathlib import Path
import hashlib, json, sys
p, tree = map(Path, sys.argv[1:])
sealed = json.loads((p/"evidence/stage_pins.json").read_text())
assert hashlib.md5((p/"patch.diff").read_bytes()).hexdigest() == sealed["md5"]
assert all(hashlib.md5((tree/k).read_bytes()).hexdigest() == d for k, d in sealed["tree"].items())
PY
{ date -u; md5sum "$p/patch.diff"; python3 -B "$p/tests/live_rules.py"; } >"$p/evidence/rules-release.txt"
if [[ "$mode" != --finish ]]; then
    check final-norm bash "$p/tests/norm_probe.sh"
    check final-gloo bash "$p/tests/rows_integration.sh" "$tree"
    check final-router bash "$p/tests/router_gpu.sh" "$s/b" "$tree"
    check final-router-cost bash "$p/tests/router_cost.sh"
    check final-overlap bash "$p/tests/router_overlap.sh"
    check final-router-replay bash "$p/tests/router_replay.sh"
    check final-gloo4 bash "$p/tests/rows_integration.sh" "$tree" 4
    check final-upstream bash "$p/tests/upstream.sh"
    check d-mq bash "$p/tests/mq_probe.sh" --tree "$tree" --tag final
    check d-prepare bash "$p/tests/draft_probe.sh"
    check d-probs bash "$p/tests/sample_probe.sh"
    check d-integration bash "$p/tests/dflash_integration.sh"
    integration=$(awk '/^DFLASH_INTEGRATION_RESULTS /{print $2}' "$p/evidence/d-integration.log")
    cp "$integration/integration-results.json" "$p/evidence/d-integration.json"
    check d-upstream bash "$p/tests/d_upstream.sh"
    check d-topology bash "$p/tests/d_upstream.sh" --topology
    check final-inherited bash "$p/tests/inherited.sh"
    check final-compiler bash "$p/tests/compile.sh"
fi
if [[ "$mode" == --smaller ]]; then
    echo "Partial gate batch complete on $(md5sum "$p/patch.diff"). Full-capacity gates pending."
    exit 0
fi
check final-boundary bash "$p/tests/boundary_gpu.sh"
check final-capture bash "$p/tests/rows_capture.sh" "$tree"
check final-controls python3 -I -B "$p/tests/controls.py"
python3 -B "$p/tests/receipts.py" --stage "$V2I_STAGE_DIR" | tee "$p/evidence/verdict.txt"
echo G_LOCAL_QUALIFICATION_PASS
