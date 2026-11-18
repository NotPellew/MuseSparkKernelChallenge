#!/bin/bash
# One local GPU under dev/gpurun. Distinct processes, same kernels, and ABBA order.
set -eu
d=$(realpath "$(dirname "$0")/..")
w=$(mktemp -d "${DEV_JOB_SCRATCH:?}/bench.XXXXXX")
mkdir -p "$w/parent" "$w/fixture" "$w/triton"
cp -a "$DEV_JOB_SCRATCH/graph-cand/python" "$w/parent/"
python3 -B - "$d" "$w" <<'PY'
import os,sys,subprocess
from pathlib import Path
d,w=map(Path,sys.argv[1:]);sys.path.insert(0,str(d/'tests'))
from pins import LAYER, PKG, added_source, patch_parts, digest
parent=d.parent/(d/'evidence/parent.txt').read_text().strip()
parts=patch_parts(parent/'patch.diff')
r=PKG+'/runner.py'
(w/'parent'/r).write_bytes(added_source(parts[r]))
base=Path(os.environ['DEV_JOB_SCRATCH'])/'base'/LAYER
(w/'parent'/LAYER).write_bytes(subprocess.run(['patch','-s','--fuzz=0','-o','-',str(base)],input=parts[LAYER],capture_output=True,check=True).stdout)
for line in (parent/'evidence/tree.md5').read_text().splitlines():
    expected,f=line.split('  ',1);assert digest((w/'parent'/f).read_bytes())==expected
PY
cp serving/m0e_v2g_20261116/tests/{node_image.py,standin_wgs.py} "$w/fixture/"
cat "$d/tests/standin.py" >> "$w/fixture/standin_wgs.py"
echo 'StandInExt.wgs_grouped_forward = wgs_grouped_forward' >> "$w/fixture/standin_wgs.py"
cp "$d/tests/bench.py" "$w/fixture/"
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
for pair in 1-parent 2-D 3-D 4-parent; do
    arm=${pair#*-}
    tree="$DEV_JOB_SCRATCH/graph-cand"
    [[ $arm != parent ]] || tree="$w/parent"
    test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
    OKC_MEM=8G dev/gpurun docker run --rm --gpus all --network none --memory=8g --memory-swap=8g \
        --cpuset-cpus=6,7,14,15 --cpu-shares=2 --user "$(id -u):$(id -g)" \
        -v "$tree:/ctree:ro" -v "$w/fixture:/fixture:ro" -v "$d/evidence:/out" -v "$w/triton:/cache" \
        -e HOME=/tmp -e TRITON_CACHE_DIR=/cache -e PYTHONPATH=/ctree/python -e PYTHONDONTWRITEBYTECODE=1 \
        --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /fixture/bench.py "$arm" "/out/bench-$pair.json"
done
