#!/usr/bin/env bash
# Everything, in the order the README's section 10 lists it; every GPU job goes through dev/gpurun (8 GB cap, GPU lock).
#   dev/upstream/moe_w4a16/tests/run_all.sh [outdir]          (default outdir: evidence/)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
PY=.venv-judge/bin/python
P=dev/upstream/moe_w4a16
OUT=${1:-$P/evidence}
mkdir -p "$OUT"
rc=0
{ echo "# environment of the evidence runs ($(date -u +%FT%TZ))"
  $CUDA_HOME/bin/nvcc --version | tail -2
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
  echo "-- board file"; md5sum problems/moe_w4a16/cand_r18_fb.py
  echo "-- csrc / package (this directory)"; (cd $P && md5sum csrc/* muse_moe/*.py)
} > "$OUT/environment.txt" 2>&1
OKC_NOLOCK=1 dev/gpurun $PY -I $P/tests/test_dispatch_vs_board.py > "$OUT/test_dispatch_vs_board.log" 2>&1 || rc=1
dev/gpurun $PY -I $P/tests/test_repack.py > "$OUT/test_repack.log" 2>&1 || rc=1
dev/gpurun $PY -I $P/tests/test_correctness.py --set all --seed 11 --replays 3 > "$OUT/test_correctness_all.log" 2>&1 || rc=1
dev/gpurun $PY -I $P/tests/test_correctness.py --set boundary --seed 99 --replays 5 > "$OUT/test_correctness_seed99.log" 2>&1 || rc=1
dev/gpurun $PY -I $P/tests/test_identity.py --set all --seed 777 > "$OUT/test_identity_all.log" 2>&1 || rc=1
dev/gpurun $PY -I $P/tests/test_identity.py --set all --seed 4242 > "$OUT/test_identity_seed4242.log" 2>&1 || rc=1
$P/tests/run_poison.sh "$OUT" > "$OUT/poison_summary.txt" 2>&1 || rc=1
$P/tests/run_sanitizer.sh all "$OUT" > "$OUT/sanitizer_summary.txt" 2>&1 || rc=1
OKC_NOLOCK=1 dev/gpurun $P/tools/run_sass_compare.sh "$OUT" > "$OUT/sass_summary.txt" 2>&1 || rc=1
for f in test_dispatch_vs_board test_repack test_correctness_all test_correctness_seed99 test_identity_all test_identity_seed4242; do
  echo "$f: $(tail -2 $OUT/$f.log | tr '\n' ' ')"
done
cat "$OUT/poison_summary.txt" "$OUT/sanitizer_summary.txt" "$OUT/sass_summary.txt" | cut -c1-180
exit $rc
