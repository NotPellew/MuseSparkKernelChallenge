#!/usr/bin/env bash
# Offline, exact image, private overlays. One caller-owned dev-job at nice 19.
set -eu -o pipefail
box=$(realpath "$(dirname "$0")")
arms=$(realpath "$box/../..")
tok=$(realpath "$1")
config=$(realpath "$2")
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
for arm in stock B E; do
  docker run --rm --pull=never --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=4g --memory-swap=4g \
    -v "$box:/packet:ro" -v "$arms/B/patch.diff:/arms/B/patch.diff:ro" -v "$arms/B/evidence/tree.md5:/arms/B/evidence/tree.md5:ro" \
    -v "$arms/E/patch.diff:/arms/E/patch.diff:ro" -v "$arms/E/evidence/tree.md5:/arms/E/evidence/tree.md5:ro" \
    -v "$tok:/tokenizer.json:ro" -v "$config:/original-config.json:ro" -e TOKENIZERS_PARALLELISM=false \
    -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /usr/bin/nice "$image" -n 19 ionice -c3 bash -euc '
      mkdir /out
      python3 -B /packet/setup.py "$1"
      if [[ $1 == E ]]; then
        python3 -B /packet/prompts.py /sgl-workspace/sglang/python/sglang/srt /tokenizer.json /tmp/requests
        python3 -B /packet/http_test.py /tmp/requests
        cd /packet
        python3 -B - <<PY
import argparse,json
from pathlib import Path
from sglang.srt.server_args import ServerArgs
from stage_weights import trim_config
from sglang.srt.utils.hf_transformers_utils import get_config
p=argparse.ArgumentParser()
ServerArgs.add_cli_args(p)
args=p.parse_args(json.loads(Path("launch.json").read_bytes())["args"])
assert args.language_only and args.speculative_algorithm is None and args.tp_size==args.ep_size==8
assert args.cuda_graph_bs_prefill==[256,8704,16384] and args.chunked_prefill_size==16384
Path("/tmp/config.json").write_bytes(trim_config(Path("/original-config.json").read_bytes()))
cfg=get_config("/tmp",trust_remote_code=False)
assert cfg.text_config.num_hidden_layers==6 and cfg.text_config.layer_types.count("full_attention")==2
print("CLI_CONFIG_PROMPTS_OK")
PY
      fi
      echo "IMAGE_CHECK_OK $1"
    ' bash "$arm"
done
