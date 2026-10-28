#!/usr/bin/env bash
# Build a candidate's torch extensions LOCALLY inside the judge image (same digest as the box,
# lmsysorg/sglang@sha256:8cfc5a72...), then copy the build dirs the box does not have yet into its cache, so box jobs skip
# the 50-300 s compile. Verified 2026-10-28: a local build's SASS is identical to the box's (cuobjdump md5), and
# build.ninja is byte-identical.
# usage: bash dev/tools/localwarm.sh <warm_script.py> <candidate.py> [parts...]   (e.g. decode: problems/decode_layer/rebase/lab/warm_build.py)
#        LOCALWARM_NOPUSH=1 to only build locally.   Memory: --memory=12g (no swap), MAX_JOBS=3, holds all 3 global compile slots (29 GB PC; 2026-10-28 freeze).
set -uo pipefail
cd "$(dirname "$0")/../.."
WS=$1; CAND=$2; shift 2
CACHE=${LOCALWARM_CACHE:-$HOME/okc_torch_ext}; mkdir -p "$CACHE"
before=$(ls "$CACHE")
# take ALL 3 global compile slots (dev/tools/nvcc13): the container runs MAX_JOBS=3 compiles of its own
okc_fds=()
for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; okc_fds+=("$f"); done
docker run --rm --memory=12g --memory-swap=12g -e MAX_JOBS=3 -e TORCH_EXTENSIONS_DIR=/okc_cache/torch_ext -e TORCH_CUDA_ARCH_LIST=9.0a \
  -v "$PWD":/work -v "$CACHE":/okc_cache/torch_ext -w /work lmsysorg/sglang:dev-muse-spark-open \
  python3 dev/tools/localbuild_shim.py "$WS" "$CAND" "$@" 2>&1 | grep -vE "No CUDA runtime|cloud-native|^\s*$" | tail -3
for f in "${okc_fds[@]}"; do exec {f}>&-; done   # release the compile slots before the (slow) push
[[ "${LOCALWARM_NOPUSH:-0}" == 1 ]] && exit 0
st=$(bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}'); [[ "$st" == RUNNING ]] || { echo "localwarm: box not RUNNING; built locally only"; exit 0; }
BOX=/home/okc/MuseSparkKernelChallenge/h200/results/.cache/torch_ext
have=$(ssh -o BatchMode=yes okc-h200p "ls $BOX" 2>/dev/null)
n=0
for d in $(ls "$CACHE"); do
  grep -qx "$d" <<<"$have" && continue
  rsync -a "$CACHE/$d" "okc-h200p:/tmp/lw_$d/" 2>/dev/null && ssh -o BatchMode=yes okc-h200p "sudo -n mkdir -p $BOX && sudo -n mv /tmp/lw_$d/$d $BOX/ && sudo -n rm -f $BOX/$d/lock" 2>/dev/null && n=$((n+1)) && echo "pushed $d"
done
echo "localwarm: pushed $n new build dirs to the box cache"
