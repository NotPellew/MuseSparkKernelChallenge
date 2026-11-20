#!/usr/bin/env bash
# The disposable container inherits the sealed judge-image stack. Overlay only pinned wheels.
set -Eeuo pipefail
box=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$box/config.sh"
packet="/repo/$packet_rel"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HOME=/tmp/pr4a-home
mkdir -p "$HOME"
if [[ -d /host-nsys ]] && ! command -v nsys >/dev/null; then
    shopt -s nullglob
    paths=(/host-nsys/*/bin/nsys)
    if (( ${#paths[@]} )); then
        nsys_path=$(printf '%s\n' "${paths[@]}" | sort -V | tail -1)
        export PATH="${nsys_path%/*}:$PATH"
    fi
fi

if [[ ${1:-} == --setup ]]; then
    date -u
    py=$(command -v python3)
    "$py" -c 'import sys, torch; print(sys.version, torch.__version__, torch.version.cuda); assert sys.version_info[:2] == (3, 12) and torch.__version__ == "2.14.1+cu130"'
    nvcc --version
    nsys --version
    PIP_CONFIG_FILE=/dev/null "$py" -m pip --isolated --disable-pip-version-check install --no-cache-dir \
        --no-index --find-links "$box/stage/wheels" --only-binary=:all: --no-deps --no-compile \
        -r "$box/requirements.txt"
    "$py" -c 'import pytest, tvm_ffi, sgl_kernel; from cuda.bindings import nvrtc; print("NVRTC", nvrtc.nvrtcVersion()); assert nvrtc.nvrtcVersion()[0] == 0'
    bash "$box/unpack.sh" "$box/stage" /work/sglang.git
    bash "$packet/run.sh" --check /repo /work/sglang.git
    date -u
    exit
fi

deadline=${1:?epoch deadline}
t0=$((deadline - cap))
setup_left=$((t0 + setup_end - $(date +%s) - 10))
(( setup_left > 0 )) || { echo 'setup window exhausted'; exit 3; }
setup_rc=0
timeout --kill-after=10s "${setup_left}s" bash "$0" --setup > /evidence/setup.log 2>&1 || setup_rc=$?
printf '%s\n' "$setup_rc" > /evidence/setup.rc
(( setup_rc == 0 )) || exit 3

# Contain the existing --execute body directly with the shorter absolute window.
# Its own CLI uses a separate 105-minute limit when invoked outside this wrapper.
left=$((t0 + work_end - $(date +%s) - 20))
max_work=$((work_end - setup_end - 20))
(( left > 0 )) || exit 3
(( left <= max_work )) || left=$max_work
printf 'measurement_start_utc=%s timeout_seconds=%s kill_after_seconds=20\n' \
    "$(date -u +%FT%TZ)" "$left" > /evidence/measurement.window
run_rc=0
timeout --kill-after=20s "${left}s" bash "$packet/run.sh" --execute \
    /repo /work/sglang.git /work/packet "$(command -v python3)" > /evidence/measurement.log 2>&1 || run_rc=$?
printf '%s\n' "$run_rc" > /evidence/measurement.rc

# A failed P4 check can stop the sealed scorer after both captures. Record both
# phase summaries when available, with their original verdicts and exit codes.
for phase in clean profile; do
    if [[ -s /work/packet/p4-$phase.csv && ! -f /work/packet/p4-$phase.json ]]; then
        p4_rc=0
        python3 "/repo/dev/research/timing_table/tools/p4_validity.py" "/work/packet/p4-$phase.csv" \
            --json "/work/packet/p4-$phase.json" >> /evidence/p4-postcheck.log 2>&1 || p4_rc=$?
        printf '%s %s\n' "$phase" "$p4_rc" >> /evidence/p4-postcheck.log
    fi
done
(( run_rc == 0 )) || exit 3
