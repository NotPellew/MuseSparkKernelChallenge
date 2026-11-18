#!/bin/bash
# Run inside D/tests/managed.sh with MAX_JOBS=1 and CPU affinity already set.
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
s=${DEV_JOB_SCRATCH:?}
export V2I_STAGE_DIR=${V2I_STAGE_DIR:-d_release}
e="$d/evidence"
check() {
    local name=$1
    shift
    dev-job slots
    free -g
    test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
    date -u +"%FT%TZ start $name"
    "$@" >"$e/$name.log" 2>&1
    date -u +"%FT%TZ pass $name"
}
check release-stage python3 -I -B "$d/tests/stage1.py"
check mq-final bash "$d/tests/mq_probe.sh" --tree "$s/$V2I_STAGE_DIR/tree_v2g" --tag final
check release-prepare bash "$d/tests/draft_probe.sh"
check release-probs bash "$d/tests/sample_probe.sh"
check release-integration bash "$d/tests/dflash_integration.sh"
integration=$(awk '/^DFLASH_INTEGRATION_RESULTS /{print $2}' "$e/release-integration.log")
test -f "$integration/integration-results.json"
python3 -B "$d/analysis/profile.py" "$integration"
check upstream bash "$d/tests/upstream.sh"
check inherited bash "$d/tests/inherited.sh"
check compiler bash "$d/tests/compile.sh"
check release-controls python3 -I -B "$d/tests/controls.py"
echo D_QUALIFIED
