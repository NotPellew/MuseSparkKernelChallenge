#!/usr/bin/env bash
# Serve the tiny 2-layer Muse Spark (make_tiny.py here) with the judge's live launch args on SGLang 297e54fd, TP1/EP1.
#
#   MODEL=$HOME/tiny-muse PY=python3 bash serving/tools/tiny_muse_297e54fd/launch_tiny.sh
#   DFLASH=1 MODEL=$HOME/tiny-muse bash .../launch_tiny.sh       # + the tiny drafter (make_tiny.py --draft)
#   extra args after the script name are appended (a later flag overrides an earlier one in SGLang's parser)
#
# Live args: serving/organizer_snapshot_20261110T1646Z/serving_api.json, launch.args and launch.env. Changes for one GPU:
#   --model-path / --speculative-draft-model-path  -> the tiny model / its draft/ dir
#   --tp-size 8 --ep-size 8                         -> 1 / 1 (the rank keeps all 32 tiny experts: one EP8 shard's shape)
#   --context-length 131072                         -> 32768 (the tiny max_position_embeddings)
#   --hicache-size 160                              -> 1 (GB). The judge gives each of its 8 ranks 160 GB. A tiny token is
#                                                      16 kv heads x 64 x (K+V) x 1 B (FP8) = 2 KiB per layer; SGLang splits
#                                                      the 1 GB into a full-layer pool of 271,268 tokens (0.56 GB) and a
#                                                      sliding-layer pool of 217,014 tokens (0.44 GB) (MEASURED, dev PC,
#                                                      2026-11-10), about 40x the stage 2b client's largest load
#                                                      (4 conversations x ~1.3K tokens). It keeps the fixed-size host-pool
#                                                      path the judge takes (pool_host/base.py:221-224) and passes the
#                                                      10 GiB host-reserve check (pool_host/base.py:104-108) on the 196 GiB
#                                                      H200 VM and in a 16 GB container on the dev PC. 1 is the smallest
#                                                      value: the flag is an int, 0 means ratio sizing. The host pools are
#                                                      smaller than the device pool, so SGLang warns (L2 cache effect
#                                                      reduced); at 2b's load neither host pool fills.
#   --speculative-algorithm DFLASH, --speculative-num-draft-tokens 8, --speculative-draft-attention-backend fa4
#                                                   -> only with DFLASH=1 (stage 2b runs without a drafter)
#   --skip-tokenizer-init                           -> added: the tiny tokenizer is synthetic; client.py sends input_ids
# Everything else is verbatim, including --moe-runner-backend marlin and --mm-feature-transport cpu.
set -euo pipefail

MODEL=${MODEL:-$HOME/tiny-muse}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-30000}
PY=${PY:-python3}
EXTRA=()

if [[ ${DFLASH:-0} == 1 ]]; then
  DRAFT=${DRAFT:-$MODEL/draft}
  [[ -f "$DRAFT/config.json" ]] || { echo "DFLASH=1: no drafter at $DRAFT (build with make_tiny.py --draft)" >&2; exit 2; }
  EXTRA+=(--speculative-draft-model-path "$DRAFT"
          --speculative-algorithm DFLASH
          --speculative-num-draft-tokens 8
          --speculative-draft-attention-backend fa4)
fi

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_TIMEOUT_KEEP_ALIVE=1800

echo "serving $MODEL on $HOST:$PORT (tp1/ep1, marlin, dflash=${DFLASH:-0})" >&2
exec "$PY" -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp-size 1 --ep-size 1 \
  --quantization modelopt_fp4 \
  --moe-runner-backend marlin \
  --mem-fraction-static 0.85 \
  "${EXTRA[@]}" \
  --mm-feature-transport cpu \
  --enable-hierarchical-cache \
  --hicache-size 1 \
  --chunked-prefill-size 16384 \
  --context-length 32768 \
  --enable-cache-report \
  --incremental-streaming-output \
  --random-seed 1234 \
  --max-running-requests 32 \
  --cuda-graph-max-bs-decode 32 \
  --skip-tokenizer-init \
  --host "$HOST" --port "$PORT" \
  "$@"
