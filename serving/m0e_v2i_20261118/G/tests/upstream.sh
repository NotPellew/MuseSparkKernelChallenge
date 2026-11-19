#!/bin/bash
# Upstream tests for the inner graph output contract, row shapes and DFLASH captures.
set -euo pipefail
tree="$DEV_JOB_SCRATCH/${V2I_STAGE_DIR:?}/tree_v2g"
work=$(mktemp -d "$DEV_JOB_SCRATCH/e-upstream.XXXXXXXX")
mkdir "$work/cache" "$work/tmp"
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
unit=/tree/test/registered/unit
OKC_MEM=8G dev/gpurun docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" \
  --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g \
  -v "$tree:/tree:ro" -v "$work:/w" -e HOME=/w -e TMPDIR=/w/tmp -e PYTHONPATH=/tree/python \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e MAX_JOBS=1 -e TRITON_CACHE_DIR=/w/cache \
  --entrypoint /usr/bin/nice "$image" -n 19 python3 -B -m pytest -q -p no:cacheprovider \
  "$unit/layer_boundary/test_aux_hidden_states.py" "$unit/layer_boundary/test_layernorm_sp.py" \
  "$unit/model_executor/test_aux_hidden_state_row_alignment.py" \
  "$unit/model_executor/model_runner_components/test_aux_hidden_state_capture.py" \
  "$unit/layers/muse_spark/test_muse_spark_runner_dispatch.py"
