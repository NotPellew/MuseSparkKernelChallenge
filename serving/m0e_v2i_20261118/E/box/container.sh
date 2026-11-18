#!/usr/bin/env bash
set -Eeuo pipefail
TOKENIZERS_PARALLELISM=false python3 -B /packet/prompts.py /sgl-workspace/sglang/python/sglang/srt /models/target/tokenizer.json /tmp/e-prompts
python3 -B /packet/setup.py "$1" "$2"
if [[ $2 == trace ]]; then
  nsys profile -t cuda,nvtx,osrt --osrt-threshold=50000 --sample=none --cpuctxsw=none \
    --cuda-graph-trace=node:nvtx-precapture --capture-range=nvtx --nvtx-capture=E_CAPTURE \
    --capture-range-end=stop --wait=all -o /out/request python3 -Bu /packet/arm.py "$1" "$2"
  nsys export --type sqlite -o /out/request.sqlite /out/request.nsys-rep
  python3 -B /packet/trace.py /out/request.sqlite /out "$1"
else
  python3 -Bu /packet/arm.py "$1" "$2"
fi
