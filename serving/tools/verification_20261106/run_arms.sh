#!/usr/bin/env bash
for a in stock:a:0 stock:b:0 patched:p:1; do
  IFS=: read arm tag kt <<< "$a"; out=/var/tmp/stagecheck2_TWWp5d/arms/$tag; mkdir -p $out
  echo "=== $a $(date -u)"; grep MemAvailable /proc/meminfo
  docker run --rm --name stagecheck_$tag --gpus all --memory=16g --memory-swap=16g -e ARM=$arm -e KILLTEST=$kt -e MAX_JOBS=1     -v /home/yannic/Documents/Repos/MuseSparkKernelChallenge:/work:ro -v /var/tmp/stagecheck2_TWWp5d/tiny-muse:/tiny:ro -v $out:/out -v /var/tmp/stagecheck2_TWWp5d/cache:/root/.cache     -v /var/tmp/stagecheck2_TWWp5d/inner.sh:/inner.sh:ro -v /var/tmp/stagecheck2_TWWp5d/m0e.diff:/patch.diff:ro -w /tmp lmsysorg/sglang:dev-muse-spark-open timeout 1200 bash /inner.sh 2>&1     | grep -vE 'NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|CUDA Version|== CUDA' | tee $out/driver.log | tail -30
  grep -q 'healthy after' $out/driver.log || { echo "arm $a not healthy: stop"; break; }
done
echo "=== done $(date -u)"
