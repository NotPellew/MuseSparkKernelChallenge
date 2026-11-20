#!/usr/bin/env bash
# Run inside a prepared one-H200 environment under the owner's VM budget.
set -Eeuo pipefail
packet=$(cd -- "$(dirname -- "$0")" && pwd -P)

check_inputs() {
    local ours=$1 sgl=$2
    (cd "$packet" && md5sum -c MD5SUMS)
    # shellcheck source=/dev/null
    source "$packet/pins.sh"
    local actual
    actual=$(md5sum "$ours/serving/m0e_v2i_20261118/G/patch.diff")
    [[ ${actual%% *} == "$G_MD5" ]]
    actual=$(md5sum "$ours/dev/research/timing_table/tools/p4_validity.py")
    [[ ${actual%% *} == "$P4_MD5" ]]
    [[ $(git -C "$sgl" rev-parse "$BASE^{commit}") == "$BASE" ]]
    [[ $(git -C "$sgl" rev-parse "$WGS^{commit}") == "$WGS" ]]
    [[ $(git -C "$sgl" rev-parse "$HUMMING^{commit}") == "$HUMMING" ]]
    [[ $(git -C "$sgl" merge-base "$BASE" "$HUMMING") == "$HUMMING_BASE" ]]
    [[ $(git -C "$sgl" rev-parse "$WGS^{tree}") == "$WGS_TREE" ]]
    actual=$(humming_diff "$sgl" | md5sum)
    [[ ${actual%% *} == "$HUMMING_DIFF_MD5" ]]
    echo "SGLang main $BASE | WGS $WGS ($WGS_TREE) | Humming $HUMMING"
    echo "G $G_MD5 | Humming Python delta $HUMMING_DIFF_MD5 | P4 $P4_MD5"
}

humming_diff() {
    git -C "$1" -c diff.abbrev=40 diff --binary --no-renames --no-ext-diff --no-textconv \
        --src-prefix=a/ --dst-prefix=b/ "$HUMMING_BASE" "$HUMMING" -- python/sglang
}

prepare_tree() {
    local repo=$1 rev=$2 dest=$3
    mkdir "$dest"
    git -C "$repo" archive "$rev" python test/registered/kernels/ops/moe test/registered/kernels/benchmark/moe | tar -xf - -C "$dest"
}

clock_start() {
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu \
        --format=csv,noheader -lms 100 > "$out/p4-$1.csv" &
    clock_pid=$!
}

clock_stop() {
    if [[ -n ${clock_pid:-} ]]; then
        kill "$clock_pid" 2>/dev/null || true
        wait "$clock_pid" 2>/dev/null || true
        clock_pid=
    fi
}

arm_run() {
    local arm=$1 mode=$2 prefix=$3
    export PYTHONPATH="$out/src/$arm/python"
    export SGLANG_JIT_CACHE_DIR="$out/cache/$arm"
    if [[ $mode == profile ]]; then
        nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --output="$prefix" "$py" "$packet/bench.py" "$arm" "$mode" "$prefix.json"
    else
        "$py" "$packet/bench.py" "$arm" "$mode" "$prefix.json"
    fi
}

phase() {
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" >> phases.tsv
}

execute() {
    local ours=$1 sgl=$2 out=$3 py=$4 arm index order
    check_inputs "$ours" "$sgl"
    mkdir -- "$out"  # refuse every existing directory
    export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1 TZ=UTC
    export XDG_CACHE_HOME="$out/cache/xdg" TORCH_EXTENSIONS_DIR="$out/cache/g"
    export CUDA_CACHE_PATH="$out/cache/cuda" TRITON_CACHE_DIR="$out/cache/triton"
    export HUGGINGFACE_HUB_OFFLINE=1 HF_HUB_OFFLINE=1
    mkdir "$out/src" "$out/cache" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
    cd "$out"
    date -u > started-utc.txt
    phase setup start
    nvidia-smi -L > gpu.txt
    [[ $(wc -l < gpu.txt) -eq 1 ]]
    nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.mem,power.limit \
        --format=csv,noheader >> gpu.txt
    nsys --version > nsys-version.txt
    "$py" - <<'PY' > software.txt
import importlib.metadata
import torch

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability() == (9, 0)
props = torch.cuda.get_device_properties(0)
assert "H200" in props.name and "NVL" not in props.name and props.multi_processor_count == 132, props
assert torch.__version__.split("+", 1)[0] == "2.14.1" and torch.version.cuda
print(props, torch.__version__, torch.version.cuda)
for name in ("apache-tvm-ffi", "sglang-kernel", "humming-kernels", "pytest"):
    print(name, importlib.metadata.version(name))
assert importlib.metadata.version("apache-tvm-ffi") == "0.1.11"
assert importlib.metadata.version("humming-kernels") == "0.1.18"
assert importlib.metadata.version("sglang-kernel") == "0.4.11"
PY
    prepare_tree "$sgl" "$WGS" "$out/src/wgs"
    prepare_tree "$sgl" "$WGS" "$out/src/wgs-aa"
    prepare_tree "$sgl" "$BASE" "$out/src/marlin"
    prepare_tree "$sgl" "$BASE" "$out/src/humming"
    humming_diff "$sgl" | git -C "$out/src/humming" apply --whitespace=nowarn
    mkdir "$out/src/g"
    git -C "$out/src/g" apply --include='python/sglang/srt/layers/moe/muse_spark_wgs/*' \
        "$ours/serving/m0e_v2i_20261118/G/patch.diff"

    export PYTHONPATH="$out/src/wgs/python" SGLANG_JIT_CACHE_DIR="$out/cache/wgs"
    phase setup done
    phase tests start
    local test_dir="$out/src/wgs/test/registered/kernels/ops/moe"
    "$py" -m pytest -p no:cacheprovider -q \
        "$test_dir/test_muse_spark_wgs.py" "$test_dir/test_muse_spark_wgs_cpu.py" \
        --junitxml="$out/tests.xml" > "$out/tests.log" 2>&1
    "$py" - "$out/tests.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

totals = ET.parse(sys.argv[1]).getroot().find("testsuite").attrib
assert all(int(totals[k]) == 0 for k in ("skipped", "errors", "failures")), totals
assert int(totals["tests"]) == 169, totals
PY
    phase tests done
    phase parity start
    "$py" "$packet/parity.py" "$out/src/g/python/sglang/srt/layers/moe" > "$out/parity.log" 2>&1

    phase parity done
    phase warm start
    for arm in wgs wgs-aa marlin humming; do
        arm_run "$arm" warm "$out/warm-$arm" > "$out/warm-$arm.log" 2>&1
    done
    "$py" "$packet/score.py" --check-warm "$out"
    phase warm done

    trap clock_stop EXIT
    trap 'exit 3' TERM INT
    local p4="$ours/dev/research/timing_table/tools/p4_validity.py"
    phase clean start
    clock_start clean
    index=0
    for order in 'wgs wgs-aa marlin humming' 'wgs-aa humming wgs marlin'  \
                 'marlin wgs humming wgs-aa' 'humming marlin wgs-aa wgs'; do
        for arm in $order; do
            arm_run "$arm" time "$out/time-$index-$arm" > "$out/time-$index-$arm.log" 2>&1
        done
        index=$((index + 1))
    done
    clock_stop
    "$py" "$packet/score.py" --clean "$out" "$p4"
    phase clean done
    phase profile start
    clock_start profile
    for arm in humming wgs marlin wgs-aa; do
        arm_run "$arm" profile "$out/profile-$arm" > "$out/profile-$arm.log" 2>&1
        nsys export --type sqlite --output "$out/profile-$arm.sqlite" \
            "$out/profile-$arm.nsys-rep" > "$out/export-$arm.log" 2>&1
    done
    clock_stop
    phase profile done
    phase score start
    unset PYTHONPATH
    "$py" "$packet/score.py" "$out" "$p4"
    phase score done
    date -u > finished-utc.txt
}

if [[ ${1:-} == --check && $# -eq 3 ]]; then
    check_inputs "$(realpath "$2")" "$(realpath "$3")"
elif [[ ${1:-} == --execute && $# -eq 5 ]]; then
    shift
    execute "$@"
elif [[ $# -eq 4 ]]; then
    if timeout --kill-after=30s 6270s bash "$0" --execute \
        "$(realpath "$1")" "$(realpath "$2")" "$(realpath -m "$3")" "$(realpath -s "$4")"; then
        echo 'PR4A VERDICT VALID'
    else
        echo 'PR4A VERDICT INVALID'
        exit 3
    fi
else
    echo "usage: $0 OURS SGLANG ABSENT_RESULTS_DIR ENV_PYTHON" >&2
    echo "       $0 --check OURS SGLANG" >&2
    exit 3
fi
