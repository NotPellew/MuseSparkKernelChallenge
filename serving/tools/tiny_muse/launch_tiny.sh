#!/usr/bin/env bash
# Serve the tiny 2-layer Muse Spark with the judge's flags adapted to TP1/EP1.
#
#   MODEL=$HOME/tiny-muse bash serving/tools/tiny_muse/launch_tiny.sh
#   DFLASH=1 DRAFT=$HOME/tiny-muse bash .../launch_tiny.sh     # + the tiny drafter
#
# Judge flags (serving/RULES.md), and what changed for one GPU:
#   --tp-size 8 --ep-size 8            -> 1 / 1   (one GPU; each rank is then its
#                                                  own EP8 shard: 32 local experts
#                                                  of the tiny model's 32)
#   --context-length 131072            -> 32768   (tiny config; KV pool fits 16 GB)
#   --speculative-draft-model-path ... -> only with DFLASH=1 (the tiny drafter is a
#                                        plumbing stand-in, not the real 5x28672 one)
#   everything else is verbatim, including --moe-runner-backend marlin: on sm_120
#   the auto rule would pick the SM100+ FlashInfer kernel, which cannot run there.
#
# --skip-tokenizer-init: the checkpoint ships no tokenizer (the real one is inside
# the gated repo), so the client sends input_ids. See client.py.
set -euo pipefail

MODEL=${MODEL:-$HOME/tiny-muse}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-30000}
PY=${PY:-python}
EXTRA=()

if [[ ${DFLASH:-0} == 1 ]]; then
  # DRAFT must be a *model directory* (config.json + weights). The tiny target
  # ships no tiny drafter yet: draft_config.json in $MODEL is a down-scaled
  # DFlash2 config kept for reference, not a loadable checkpoint.
  DRAFT=${DRAFT:?set DRAFT to a drafter model directory for DFLASH=1}
  EXTRA+=(--speculative-algorithm DFLASH
          --speculative-num-draft-tokens 8
          --speculative-draft-model-path "$DRAFT")
fi

echo "serving $MODEL on $HOST:$PORT (tp1/ep1, marlin, dflash=${DFLASH:-0})" >&2
exec "$PY" -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp-size 1 --ep-size 1 \
  --quantization modelopt_fp4 \
  --moe-runner-backend marlin \
  --mem-fraction-static 0.85 \
  --enable-hierarchical-cache \
  --chunked-prefill-size 16384 \
  --context-length 32768 \
  --enable-cache-report \
  --incremental-streaming-output \
  --random-seed 1234 \
  --max-running-requests 32 \
  --cuda-graph-max-bs-decode 32 \
  --skip-tokenizer-init \
  --host "$HOST" --port "$PORT" \
  "${EXTRA[@]}" "$@"
