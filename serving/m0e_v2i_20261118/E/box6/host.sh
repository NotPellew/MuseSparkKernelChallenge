#!/usr/bin/env bash
set -Eeuo pipefail
box=$(realpath "$(dirname "$0")")
arms=$(realpath "$box/../..")
models=$1
out=$2
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
priv=()
(( EUID == 0 )) || priv=(sudo -n)
dk=(docker)
docker info >/dev/null 2>&1 || dk=(sudo -n docker)
name=six-"$(basename "$out" | tr -cd 'a-zA-Z0-9_.-')"-$$
owned=0
locked=0
work=
cleanup() {
  rc=$?
  trap - EXIT TERM INT
  if ((owned)); then timeout 20 "${dk[@]}" rm -f "$name" >/dev/null || rc=3; fi
  if ((locked)); then timeout 20 "${priv[@]}" nvidia-smi -rgc > "$out/reset.log" || rc=3; fi
  if [[ -n "$work" && ${work##*/} == muse-six.???????? ]]; then
    timeout 30 "${priv[@]}" rm -rf -- "$work" || rc=3
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 3' TERM INT
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits > "$out/gpus.csv"
nvidia-smi topo -m > "$out/topology.txt"
for i in {0..7}; do
  nvidia-smi -i "$i" --query-supported-clocks=mem,gr --format=csv,noheader,nounits > "$out/steps-$i.csv"
done
python3 -B "$box/hardware.py" "$out" > "$out/clock.txt"
read -r sm mem < "$out/clock.txt"
test "$("${dk[@]}" image inspect --format '{{.Id}}' "$image")" = sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152
stage_sha=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage_sha256"])' "$out/release.json")
python3 -B "$box/stage_weights.py" "$models" --verify "$stage_sha" > "$out/verified-weights.txt"
BODY_END=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["body_end_epoch"])' "$out/release.json")
export BODY_END
locked=1
"${priv[@]}" nvidia-smi -lgc "$sm,$sm" > "$out/lock.log"
# A disposable container per load. Share only compiler caches for the same
# source arm. Weights, submitted patch and harness mounts are read-only.
work=$(mktemp -d "${BOX6_CACHE_ROOT:-/var/tmp}/muse-six.XXXXXXXX")
chmod 0755 "$work"
printf '%s\n' "$work" > "$out/cache-location.txt"
for entry in warm-stock trace-stock warm-B trace-B warm-E trace-E; do
  arm=${entry#*-}
  mode=${entry%-*}
  mkdir "$out/$entry"
  cache="$work/$arm"
  mkdir -p "$cache"
  if [[ $entry == warm-E ]]; then
    # B and E have the identical WGS builder and CUDA/C++ source. Reuse only
    # those compiler outputs, at the same in-container path. JIT/graph caches
    # for the changed SGLang model code stay private to each arm.
    for candidate in B E; do
      awk '/muse_spark_wgs\/(build.py|csrc\/)/' "$arms/$candidate/evidence/tree.md5" > "$out/wgs-$candidate.md5"
    done
    cmp "$out/wgs-B.md5" "$out/wgs-E.md5"
    mkdir -p "$cache/extensions"
    shopt -s nullglob
    for compiled in "$work"/B/extensions/sgl_muse_wgs_moe_*; do
      cp -a --no-preserve=ownership -- "$compiled" "$cache/extensions/"
    done
  fi
  echo "$entry" >> "$out/order.txt"
  "${dk[@]}" create --name "$name" --pull=never --gpus all --network none --shm-size=32g --ulimit memlock=-1:-1 \
    -v "$box:/packet:ro" -v "$arms/B/patch.diff:/arms/B/patch.diff:ro" -v "$arms/B/evidence/tree.md5:/arms/B/evidence/tree.md5:ro" \
    -v "$arms/E/patch.diff:/arms/E/patch.diff:ro" -v "$arms/E/evidence/tree.md5:/arms/E/evidence/tree.md5:ro" -v "$models:/models:ro" -v "$out/$entry:/out" -v "$cache:/compile" \
    -e TZ=UTC -e BODY_END -e MAX_JOBS=4 -e TORCH_EXTENSIONS_DIR=/compile/extensions -e SGLANG_JIT_CACHE_DIR=/compile/jit -e TRITON_CACHE_DIR=/compile/triton \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
    --entrypoint /bin/bash "$image" /packet/container.sh "$arm" "$mode" >/dev/null
  owned=1
  "${dk[@]}" start -a "$name" > "$out/$entry/driver.log" 2>&1
  test "$("${dk[@]}" inspect --format '{{.State.ExitCode}}' "$name")" -eq 0
  "${dk[@]}" rm "$name" >/dev/null
  owned=0
done
for arm in stock B E; do
  (cd "$out/trace-$arm" && sha256sum -c capture.sha256)
done
sync -f "$out"
echo CAPTURES_DURABLE
