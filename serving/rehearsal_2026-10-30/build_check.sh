#!/usr/bin/env bash
# Judge-image (nvcc 13.0, lmsysorg/sglang:dev-muse-spark-open) build of the port's 4 extensions + SASS identity
# against c1b's own build of the same 4 defines. PC only (docker); holds the 3 global compile slots via localwarm.
#   bash serving/rehearsal_2026-10-30/build_check.sh            # LOCALWARM_NOPUSH=1: never pushes to the box
# Result: out/build_check.txt, last line SASS_IDENTICAL 4/4 (or the mismatching modules).
set -uo pipefail
cd "$(dirname "$0")/../.."
R=serving/rehearsal_2026-10-30
PORT=serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py
C1B=problems/moe_w4a16/unitready/cand_push_c1b.py
C1B_CACHE=/tmp/rh_c1b_ext
mkdir -p "$R/out" "$C1B_CACHE"
{
  date -u +"start %FT%TZ"
  echo "port md5 $(md5sum $PORT | cut -c1-8)  c1b md5 $(md5sum $C1B | cut -c1-8)"
  LOCALWARM_NOPUSH=1 bash dev/tools/localwarm.sh $R/warm_port.py $PORT split
  LOCALWARM_NOPUSH=1 LOCALWARM_CACHE=$C1B_CACHE bash dev/tools/localwarm.sh problems/moe_w4a16/unitready/warm_ur.py $C1B
  docker run --rm --memory=4g -v "$HOME/okc_torch_ext":/port:ro -v "$C1B_CACHE":/c1b:ro -v "$PWD/$R":/r:ro \
    lmsysorg/sglang:dev-muse-spark-open bash /r/sass_compare.sh 2>&1 | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$"
  date -u +"end %FT%TZ"
} 2>&1 | tee "$R/out/build_check.txt"
