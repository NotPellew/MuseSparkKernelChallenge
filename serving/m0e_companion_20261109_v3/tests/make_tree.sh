#!/usr/bin/env bash
# Build a scratch tree: the base files the patch touches (git archive of a55ab7d5) + this patch applied.
#   bash serving/m0e_companion_20261109_v3/tests/make_tree.sh <empty dir> [patch]   (prints nothing on success)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$1"; PATCH="${2:-$REPO/serving/m0e_companion_20261109_v3/patch.diff}"
[ -d "$OUT" ] && [ -z "$(ls -A "$OUT")" ] || { echo "want an empty directory: $OUT" >&2; exit 2; }
git -C "$REPO/serving/sglang" archive a55ab7d5 python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py \
  python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_triton.py \
  python/sglang/srt/model_executor/model_runner_components/weight_updater.py | tar -x -C "$OUT"
(cd "$OUT" && git apply --whitespace=error-all "$PATCH")
