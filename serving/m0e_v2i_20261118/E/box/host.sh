#!/usr/bin/env bash
set -Eeuo pipefail
box=$(realpath "$(dirname "$0")")
parent=$(realpath "$box/../../B")
models=$1
out=$2
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
priv=()
(( EUID == 0 )) || priv=(sudo -n)
dk=(docker)
docker info >/dev/null 2>&1 || dk=(sudo -n docker)
name=e8-"$(basename "$out" | tr -cd 'a-zA-Z0-9_.-')"-$$
owned=0
locked=0
work=
cleanup() {
  rc=$?
  trap - EXIT TERM INT
  if ((owned)); then timeout 20 "${dk[@]}" rm -f "$name" >/dev/null || rc=3; fi
  if ((locked)); then timeout 20 "${priv[@]}" nvidia-smi -rgc > "$out/reset.log" || rc=3; fi
  if [[ -n "$work" && ${work##*/} == muse-e8.???????? ]]; then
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
python3 -B "$box/weights.py" "$models" > "$out/verified-weights.txt"
locked=1
"${priv[@]}" nvidia-smi -lgc "$sm,$sm" > "$out/lock.log"
# A disposable container per load. Share only compiler caches for the same
# source arm. Weights, submitted patch and harness mounts are read-only.
work=$(mktemp -d "${E8_CACHE_ROOT:-/var/tmp}/muse-e8.XXXXXXXX")
chmod 0755 "$work"
printf '%s\n' "$work" > "$out/cache-location.txt"
for entry in warm-A warm-B b0-A b0-B b0-A2 trace-B trace-A b1-A2 b1-B b1-A; do
  arm=${entry#*-}
  mode=${entry%-*}
  [[ $mode != b0 && $mode != b1 ]] || mode=clean
  mkdir "$out/$entry"
  cache="$work/$arm"
  mkdir -p "$cache"
  echo "$entry" >> "$out/order.txt"
  "${dk[@]}" create --name "$name" --pull=never --gpus all --network none --shm-size=32g --ulimit memlock=-1:-1 \
    -v "$box:/packet:ro" -v "$parent:/parent:ro" -v "$models:/models:ro" -v "$out/$entry:/out" -v "$cache:/compile" \
    -e TORCH_EXTENSIONS_DIR=/compile/extensions -e SGLANG_JIT_CACHE_DIR=/compile/jit -e TRITON_CACHE_DIR=/compile/triton \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
    --entrypoint /bin/bash "$image" /packet/container.sh "$arm" "$mode" >/dev/null
  owned=1
  "${dk[@]}" start -a "$name" > "$out/$entry/driver.log" 2>&1
  test "$("${dk[@]}" inspect --format '{{.State.ExitCode}}' "$name")" -eq 0
  "${dk[@]}" rm "$name" >/dev/null
  owned=0
done
python3 -B "$box/score.py" "$out"
