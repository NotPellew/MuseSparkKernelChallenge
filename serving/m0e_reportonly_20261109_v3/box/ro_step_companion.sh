#!/usr/bin/env bash
# REPORT ONLY (PREREG.md section 3.3): the companion step INSIDE its one container (cwd = the tree). Started by
# box/ro_lib.sh ro_companion as
#   docker run -d --rm --init --name m0e_ro_comp_<pid>_<epoch> ... IMAGE bash PK/box/ro_step_companion.sh DIR WORK_END OWNER CPU_CAP CPU_MIN GPU_CAP GPU_MIN
# (the container mounts the tree, this packet's box/ (read only) and DIR; nothing else)
# GPU_RUN.md's two pytest commands: the seven CPU files with CUDA hidden, then the GPU file; pytest is only probed, never
# installed. Every command under the one end WORK_END (box/ro_step_lib.sh). Writes only into DIR.
set -uo pipefail
STEP_DIR="$1"; STEP_WORK_END="$2"; STEP_OWNER="$3"; cpu_cap="$4"; cpu_min="$5"; gpu_cap="$6"; gpu_min="$7"
# shellcheck source=ro_step_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/ro_step_lib.sh"
GPU_TEST="test/registered/kernels/ops/moe/test_muse_spark_wgs.py"
CPU_TESTS="test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
step pytest_version 20 python3 -c "import pytest; print(pytest.__version__)"
[[ "$(step_readf "$STEP_DIR/pytest_version.rc")" == 0 ]] \
  || finish "not run: pytest is not importable in the judge image (pytest_version.log); nothing was installed"
cap=$(( $(step_left) - 6 - gpu_min - 6 - 6 ))   # the CPU run leaves the GPU run its minimum, both kill margins and the chown
(( cap > cpu_cap )) && cap=$cpu_cap
if (( cap >= cpu_min )); then
  # shellcheck disable=SC2086
  step cpu_companion "$cap" env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider --junitxml="$STEP_DIR/cpu_companion.xml" $CPU_TESTS
else
  echo "skipped: ${cap} s for the CPU files would leave the GPU file less than its ${gpu_min} s minimum" > "$STEP_DIR/cpu_companion.skipped"
fi
cap=$(( $(step_left) - 6 - 6 ))
(( cap > gpu_cap )) && cap=$gpu_cap
if (( cap < gpu_min )); then
  echo "not started: ${cap} s left before the step's end, the minimum is ${gpu_min} s" > "$STEP_DIR/gpu_companion.skipped"
else
  step gpu_companion "$cap" env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider --junitxml="$STEP_DIR/gpu_companion.xml" "$GPU_TEST"
fi
finish "ran: CPU exit $(step_readf "$STEP_DIR/cpu_companion.rc"), GPU exit $(step_readf "$STEP_DIR/gpu_companion.rc")"
