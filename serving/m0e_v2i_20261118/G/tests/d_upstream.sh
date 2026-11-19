#!/bin/bash
set -eu
d=$(realpath "$(dirname "$0")/..")
tree="$DEV_JOB_SCRATCH/${V2I_STAGE_DIR:?}/tree_v2g"
w=$(mktemp -d "$DEV_JOB_SCRATCH/upstream.XXXXXX")
mkdir "$w/cache" "$w/tmp"
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
unit=/tree/test/registered/unit
files=(
    "$unit/spec/test_decode_bookkeeping_ownership.py" "$unit/spec/test_dflash_overlap_hostsync.py"
    "$unit/spec/test_dflash_draft_graph_eligibility.py" "$unit/managers/test_pp_cp_rank_offsets.py"
)
if [[ ${1:-} == --topology ]]; then
    files=("$unit/distributed/test_parallel_state.py" "$unit/spec/test_dflash_dp_attention.py"
           "$unit/spec/test_dflash_logits.py" "$unit/spec/test_dflash_extra_buffer_lazy.py")
fi
OKC_MEM=8G dev/gpurun docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" \
  --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g \
  -v "$tree:/tree:ro" -v "$w:/w" -e HOME=/w -e TMPDIR=/w/tmp -e PYTHONPATH=/tree/python \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e MAX_JOBS=1 -e TRITON_CACHE_DIR=/w/cache \
  --entrypoint /usr/bin/nice "$image" -n 19 python3 -B -m pytest -q -p no:cacheprovider \
     "${files[@]}"
