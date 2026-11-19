#!/bin/bash
set -euo pipefail
p=$(realpath "$(dirname "$0")/..")
s=${DEV_JOB_SCRATCH:?}
tree="$s/${V2I_STAGE_DIR:?}/tree_v2g"
work=$(mktemp -d "$s/f-norm.XXXXXXXX")
mkdir "$work/tmp"
file=python/sglang/srt/layers/muse_spark/muse_spark_layers.py
cmp "$s/base/$file" "$tree/$file"
model=python/sglang/srt/models/muse_spark.py
patch_md5=$(python3 -B - "$p" "$tree" "$model" <<'PY'
import hashlib, json, sys
from pathlib import Path
p, tree = map(Path, sys.argv[1:3])
pins = json.loads((p / 'evidence/stage_pins.json').read_text())
assert hashlib.md5((tree / sys.argv[3]).read_bytes()).hexdigest() == pins['tree'][sys.argv[3]]
assert hashlib.md5((p / 'patch.diff').read_bytes()).hexdigest() == pins['md5']
print(pins['md5'])
PY
)
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun docker run --rm --gpus all --network none \
    --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --shm-size=256m \
    --user "$(id -u):$(id -g)" -v "$p/tests:/tests:ro" -v "$tree:/tree:ro" -v "$work:/work" \
    -e HOME=/work -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache -e PYTHONDONTWRITEBYTECODE=1 \
    -e MAX_JOBS=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e TRITON_CACHE_DIR=/work/triton \
    -e TORCH_EXTENSIONS_DIR=/work/ext -e CUDA_CACHE_PATH=/work/cuda \
    --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /tests/norm_probe.py /work "$patch_md5"
cp "$work/norm_probe.json" "$p/evidence/norm_probe.json"
python3 -I -B "$p/analysis/profile_norm.py" "$work" "$p/evidence"
