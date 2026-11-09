#!/usr/bin/env bash
# REPORT ONLY (PREREG.md section 3.1): the decode step INSIDE its one container. Started by box/ro_lib.sh ro_decode as
#   docker run -d --rm --init --name m0e_ro_dec_<pid>_<epoch> ... IMAGE bash PK/box/ro_step_decode.sh DIR WORK_END OWNER PK RUN_CAP RUN_MIN
# The CUDA source check, the fresh-build-dir check, then the probe process (box/ro_probe.py decode), each under the one
# end WORK_END (box/ro_step_lib.sh). Writes only into DIR.
set -uo pipefail
STEP_DIR="$1"; STEP_WORK_END="$2"; STEP_OWNER="$3"; pk="$4"; run_cap="$5"; run_min="$6"
# shellcheck source=ro_step_lib.sh
source "$pk/box/ro_step_lib.sh"
CUDA_SHA=b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9
step cuda_sha 15 python3 -c "import hashlib, sglang.srt.layers.moe.muse_spark_wgs.build as b; print(hashlib.sha256(b.cuda_source().encode()).hexdigest())"
[[ "$(step_readf "$STEP_DIR/cuda_sha.log")" == "$CUDA_SHA" ]] \
  || finish "not run: the container's assembled CUDA is not the patch's (cuda_sha.log; want ${CUDA_SHA:0:8})"
step build_dirs 15 python3 -c "import glob, os; from torch.utils.cpp_extension import get_default_build_root as r; root = r(); \
hits = glob.glob(os.path.join(root, 'sgl_muse_wgs_moe_*')) + glob.glob(os.path.join(root, '*', 'sgl_muse_wgs_moe_*')); \
print('ROOT', root); [print('HIT', h) for h in hits]; print('CHECKED')"
if ! grep -qx CHECKED "$STEP_DIR/build_dirs.log" 2>/dev/null || grep -q '^HIT ' "$STEP_DIR/build_dirs.log" 2>/dev/null; then
  finish "not run: the fresh container has an M0e build directory, or the check did not complete (build_dirs.log)"
fi
cap=$(( $(step_left) - 6 - 6 ))      # the probe's TERM + KILL end by end - 7: the outcome and chown keep 6 s
(( cap > run_cap )) && cap=$run_cap
(( cap >= run_min )) || finish "not run: ${cap} s left for the decode process (minimum ${run_min} s)"
t0=$(date +%s)
step probe "$cap" python3 -u "$pk/box/ro_probe.py" decode --out "$STEP_DIR/run" --budget-s $(( cap - 15 ))
rc=$?
finish "ran: the decode process exited $rc after $(( $(date +%s) - t0 )) s (cap ${cap} s)"
