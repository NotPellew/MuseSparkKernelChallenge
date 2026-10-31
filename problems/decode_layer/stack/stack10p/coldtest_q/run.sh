#!/usr/bin/env bash
# usage: run.sh <cand rel path> <label> <cache dir on host (empty = cold; reused = warm)>
set -euo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
mkdir -p "$3" /tmp/s10q/out
docker run --rm --gpus all --memory=12g --memory-swap=12g -e MAX_JOBS=3 -e PYTHONDONTWRITEBYTECODE=1 \
  -e SGLANG_JIT_CACHE_DIR=/jitc -e TRITON_CACHE_DIR=/jitc/triton \
  -v "$PWD":/work:ro -v "$3":/jitc -v /tmp/s10q/out:/out -w /work --entrypoint python lmsysorg/sglang:dev-muse-spark-open \
  /work/problems/decode_layer/stack/stack10p/coldtest_q/q_test.py "/work/$1" "$2" "/out/$2.json"
