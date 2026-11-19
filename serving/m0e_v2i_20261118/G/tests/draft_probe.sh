#!/bin/bash
set -eu
d=$(realpath "$(dirname "$0")/..")
w=$(mktemp -d "${DEV_JOB_SCRATCH:?}/draft.XXXXXX")
mkdir "$w/cache"
stage=${V2I_STAGE_DIR:?select the applied stage tree}
file=python/sglang/srt/speculative/dflash_info_v2.py
cp "$DEV_JOB_SCRATCH/$stage/tree_v2g/$file" "$w/trial.py"
python3 -B - "$d" "$file" "$w/trial.py" <<'CHECK'
from pathlib import Path
from hashlib import md5
import json,sys
d,rel,path=sys.argv[1:]
assert md5(Path(path).read_bytes()).hexdigest()==json.loads((Path(d)/'evidence/stage_pins.json').read_text())['tree'][rel]
CHECK
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
OKC_MEM=8G dev/gpurun docker run --rm --gpus all --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g \
    --network none --user "$(id -u):$(id -g)" -v "$DEV_JOB_SCRATCH/base/$file:/pinned.py:ro" -v "$d/tests:/tests:ro" -v "$w:/work" -v "$d/evidence:/out" \
    -e TRITON_CACHE_DIR=/work/cache -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e MAX_JOBS=1 -e OMP_NUM_THREADS=4 \
    --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /tests/draft_probe.py /work/trial.py /out/draft-prepare.json
