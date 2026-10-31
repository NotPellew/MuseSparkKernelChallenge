#!/usr/bin/env bash
# usage: run.sh <cand rel path> <mode>
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
docker run --rm --gpus all --memory=12g --memory-swap=12g -e MAX_JOBS=3 -e PYTHONDONTWRITEBYTECODE=1 \
  -e SGLANG_JIT_CACHE_DIR=/tmp/jitc -e TRITON_CACHE_DIR=/tmp/tritonc \
  -v "$PWD":/work:ro -v /tmp/d32/pw:/pw -w /work --entrypoint python lmsysorg/sglang:dev-muse-spark-open \
  /pw/pw_test.py "/work/$1" "$2"
