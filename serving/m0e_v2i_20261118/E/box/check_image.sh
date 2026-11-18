#!/usr/bin/env bash
# Local CPU-only conformance on the exact installed source paths in disposable overlays.
set -euo pipefail
box=$(realpath "$(dirname "$0")")
parent=$(realpath "$box/../../B")
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
tokenizer=$(realpath "$1")
for pair in A-clean A-trace B-clean B-trace; do
  docker run --rm --pull=never --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=4g --memory-swap=4g \
    -v "$box:/packet:ro" -v "$parent:/parent:ro" -v "$tokenizer:/official-tokenizer.json:ro" \
    -e TOKENIZERS_PARALLELISM=false -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint /usr/bin/nice "$image" -n 19 ionice -c3 bash -euc '
      mkdir /out
      python3 -B /packet/prompts.py /sgl-workspace/sglang/python/sglang/srt /official-tokenizer.json /tmp/e-prompts
      python3 -B /packet/setup.py "$1" "$2"
      if [[ "$1-$2" == B-trace ]]; then
        python3 -B - <<PY
import argparse,json
from pathlib import Path
from sglang.srt.server_args import ServerArgs
parser=argparse.ArgumentParser();ServerArgs.add_cli_args(parser)
args=parser.parse_args(json.loads(Path("/packet/launch.json").read_bytes())["args"])
assert args.tp_size==args.ep_size==8 and args.chunked_prefill_size==16384
print("judge image CLI accepted the sealed arguments")
PY
      fi
      echo "IMAGE_CHECK_OK $1 $2"
    ' bash "${pair%-*}" "${pair#*-}"
done
