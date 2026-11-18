#!/bin/bash
set -eu
packet="$(dirname "$(dirname "$(realpath "$0")")")"
scratch="$DEV_JOB_SCRATCH"
tree="$scratch/${V2I_STAGE_DIR:-stage1}/tree_v2g"
evidence="$packet/evidence"
py="$PWD/.venv-judge/bin/python"
cd "$tree"
md5sum -c --quiet "$packet/evidence/tree.md5"
cd - >/dev/null
available() { test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760; }
available
CUDA_VISIBLE_DEVICES= "$py" -B "$packet/tests/hopper_compile.py" "$tree" "$evidence/hopper_cubins.json"
for name in plan_gpu forward_gpu profile_gpu; do
    available
    case $name in
        plan_gpu) args=("$evidence/final_plan.json") ;;
        forward_gpu) args=("$scratch/r1" "$evidence/final_forward.json") ;;
        profile_gpu) args=("$evidence") ;;
    esac
    OKC_MEM=8G dev/gpurun "$py" -B "$packet/tests/$name.py" "$tree" "${args[@]}"
done
