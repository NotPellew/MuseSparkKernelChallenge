#!/usr/bin/env bash
# V2G T6 (DECISION_fable.md 3.4, stage 2a, TP1): a copy of serving/tools/tiny_muse_297e54fd/rehearsal_20261110/run_arm.sh
# (md5 08d74adf...) whose patch and results dir are arguments; inner.sh, launch_tiny.sh and client.py are used unchanged.
# One fresh judge-image container and server on the local RTX 5070 Ti, through dev/gpurun (shared GPU lock, job caps).
#   PATCH=<patch.diff> ARMS=<results dir> bash tiny_t6.sh TAG ARM [LOCAL-ONLY server args...]     ARM = stock | patched
# env: TINY (model dir, required), CACHE (warm cache dir, required), MEM (container RAM cap, default 16g), DFLASH (0|1),
#      LOCAL_ENV ("K=V ..."), CLIENT (1|0). Results: $ARMS/TAG/ (refused if it exists).
set -euo pipefail
REPO=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
PATCH="$(realpath "${PATCH:?set PATCH}")"
ARMS="${ARMS:?set ARMS}"
tag=$1 arm=$2; shift 2
out=$ARMS/$tag
[[ -e $out ]] && { echo "results dir $out exists: never reuse it" >&2; exit 2; }
: "${TINY:?}" "${CACHE:?}"
avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
(( avail_kb >= 12 * 1024 * 1024 )) || { echo "MemAvailable $((avail_kb / 1024)) MiB < 12 GiB: not starting" >&2; exit 3; }
mkdir -p "$out" "$CACHE"
{
  echo "tag=$tag arm=$arm dflash=${DFLASH:-0} mem=${MEM:-16g} start=$(date -u +%FT%TZ)"
  echo "local_args=$*"; echo "local_env=${LOCAL_ENV:-}"
  echo "image=$IMAGE"; echo "patch_md5=$(md5sum < "$PATCH" | cut -c1-32)"
  echo "tiny_md5:"; (cd "$TINY" && md5sum config.json generation_config.json hf_quant_config.json processor_config.json \
    tokenizer.json tokenizer_config.json special_tokens_map.json)
  grep MemAvailable /proc/meminfo; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
} > "$out/run.txt"
set +e
"$REPO/dev/gpurun" docker run --rm --name "tinyreh_${tag}_$$" --gpus all --ipc=host --ulimit memlock=-1 \
  --memory="${MEM:-16g}" --memory-swap="${MEM:-16g}" \
  -e ARM="$arm" -e LOCAL_ARGS="$*" -e LOCAL_ENV="${LOCAL_ENV:-}" -e DFLASH="${DFLASH:-0}" -e CLIENT="${CLIENT:-1}" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -v "$REPO:/work:ro" -v "$TINY:/tiny:ro" -v "$out:/out" -v "$CACHE:/root/.cache" -v "$PATCH:/patch.diff:ro" \
  --cpuset-cpus=6,7,14,15 --cpu-shares=2 \
  -w /tmp "$IMAGE" timeout 1500 bash /work/serving/tools/tiny_muse_297e54fd/rehearsal_20261110/inner.sh \
  2>&1 | grep -vE 'NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|CUDA Version|== CUDA' | tee "$out/driver.log" | tail -25
rc=${PIPESTATUS[0]}
echo "docker_rc=$rc end=$(date -u +%FT%TZ)" >> "$out/run.txt"
grep MemAvailable /proc/meminfo >> "$out/run.txt"
exit "$rc"
