#!/bin/bash
# Run only from the parent-managed dev-job. All generated files stay in its scratch.
# Usage: V2I_STAGE_DIR=d_b bash serving/m0e_v2i_20261118/D/tests/dflash_integration.sh
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
scratch=$(realpath "${DEV_JOB_SCRATCH:?run inside the pinned dev-job}")
candidate=$(realpath "$scratch/${V2I_STAGE_DIR:?name the passing D stage directory}/tree_v2g")
base="$scratch/base"
case "$candidate" in "$scratch"/*/tree_v2g) ;; *) echo 'candidate must be the applied stage tree' >&2; exit 1;; esac
work=$(mktemp -d "$scratch/dflash-integration.XXXXXX")
mkdir "$work/cache" "$work/extensions" "$work/tmp"
python3 -B - "$d" "$base" "$candidate" "$work" <<'PY'
import hashlib, json, sys
from pathlib import Path
d,base,candidate,work=map(Path,sys.argv[1:])
sys.path.insert(0,str(d/'tests'))
from pins import load
from dflash_integration import BASE_SHA256, ARCHIVE_SHA256
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base.parent/'base.tgz') == ARCHIVE_SHA256, 'pristine archive differs'
pins=load()
for rel,want in pins['tree'].items():
    assert hashlib.md5((candidate/rel).read_bytes()).hexdigest()==want, ('applied candidate differs',rel)
manifest={'archive_sha256':ARCHIVE_SHA256,'candidate_patch_md5':pins['md5'],
          'candidate_stage':candidate.parent.name,'image':'lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f',
          'files':{},'fixture_sha256':sha(d/'tests/dflash_integration.py')}
for rel,want in BASE_SHA256.items():
    assert sha(base/rel)==want, ('pristine module differs',rel)
    got=sha(candidate/rel)
    if rel not in pins['tree']:
        assert got==want, ('unmodified integration dependency differs',rel)
    manifest['files'][rel]={'base':want,'candidate':got}
(work/'source-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print('DFLASH_INTEGRATION_INPUTS_PINNED',pins['md5'],work,flush=True)
PY
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
OKC_MEM=8G dev/gpurun docker run --rm --gpus all --network none \
    --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --shm-size=256m \
    --user "$(id -u):$(id -g)" -v "$d/tests:/tests:ro" -v "$base:/base:ro" \
    -v "$candidate:/candidate:ro" -v "$work:/work" \
    -e PYTHONPATH=/base/python -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
    -e TMPDIR=/work/tmp -e TRITON_CACHE_DIR=/work/cache -e TORCH_EXTENSIONS_DIR=/work/extensions \
    -e MAX_JOBS=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
    --entrypoint /usr/bin/nice "$image" -n 19 \
    python3 -B /tests/dflash_integration.py --base /base --candidate /candidate --out /work
printf 'DFLASH_INTEGRATION_RESULTS %s\n' "$work"
