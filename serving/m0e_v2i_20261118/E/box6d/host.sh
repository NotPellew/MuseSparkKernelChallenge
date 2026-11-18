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
work=/mnt/muse6/compile
active_cache_log=
cache_after() {
  if [[ -n $active_cache_log && -s $active_cache_log/cache-before.json && ! -e $active_cache_log/cache-after.json ]]; then
    python3 -B "$box/cache_entries.py" "$work" "$active_cache_log/cache-after.json"
  fi
}
cleanup() {
  rc=$?
  trap - EXIT TERM INT
  if ((owned)); then timeout 20 "${dk[@]}" rm -f "$name" >/dev/null || rc=3; fi
  cache_after || rc=3
  if ((locked)); then timeout 20 "${priv[@]}" nvidia-smi -rgc > "$out/reset.log" || rc=3; fi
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
python3 -B "$box/cold_evidence.py"
python3 -B "$box/stage_receipt.py" "$models" "$out"
BODY_END=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["body_end_epoch"])' "$out/release.json")
export BODY_END
locked=1
"${priv[@]}" nvidia-smi -lgc "$sm,$sm" > "$out/lock.log"
test -d "$work/extensions" && test -d "$work/jit"
for arm in E B stock; do
  entry=trace-$arm
  mode=trace
  budget_rc=0
  if [[ $arm == stock ]]; then
    ts=$(python3 -B "$box/stock_budget.py" "$out" "$BODY_END" admit)
    if (( ts<0 )); then
      python3 -B "$box/stock_budget.py" "$out" "$BODY_END" record "$ts" 0
      break
    fi
  fi
  mkdir "$out/$entry"
  date -u +%s > "$out/$entry/BEGIN"
  active_cache_log=$out/$entry
  python3 -B "$box/cache_entries.py" "$work" "$active_cache_log/cache-before.json"
  echo "$entry" >> "$out/order.txt"
  cache=$work
  "${dk[@]}" create --name "$name" --pull=never --gpus all --network none --shm-size=32g --ulimit memlock=-1:-1 \
    -v "$box:/packet:ro" -v "$arms/B/patch.diff:/arms/B/patch.diff:ro" -v "$arms/B/evidence/tree.md5:/arms/B/evidence/tree.md5:ro" \
    -v "$arms/E/patch.diff:/arms/E/patch.diff:ro" -v "$arms/E/evidence/tree.md5:/arms/E/evidence/tree.md5:ro" -v "$models:/models:ro" -v "$out/$entry:/out" -v "$cache:/compile" \
    -e TZ=UTC -e BODY_END -e MAX_JOBS=12 -e CMAKE_BUILD_PARALLEL_LEVEL=12 -e TORCH_CUDA_ARCH_LIST=9.0a -e TORCH_EXTENSIONS_DIR=/compile/extensions -e SGLANG_JIT_CACHE_DIR=/compile/jit -e TRITON_CACHE_DIR=/compile/triton \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \
    --entrypoint /bin/bash "$image" /packet/container.sh "$arm" "$mode" >/dev/null
  owned=1
  if [[ $arm == stock ]]; then
    # Use docker wait so a child's own exit code 124 cannot masquerade as a budget timeout.
    "${dk[@]}" start "$name" >/dev/null
    remain=$((BODY_END-45-$(date -u +%s)))
    (( remain>0 ))
    timeout -k 2 "$remain" "${dk[@]}" wait "$name" > "$out/$entry/exit-code.txt" || budget_rc=$?
    if (( budget_rc == 124 )); then
      observed=$(date -u +%s)
      test "$("${dk[@]}" inspect --format '{{.State.Running}}' "$name")" = true
      printf '{"observed_epoch":%s,"observed_running":true}\n' "$observed" > "$out/$entry/budget-stop.json"
      "${dk[@]}" rm -f "$name" >/dev/null
      owned=0
      cache_after
      active_cache_log=
      python3 -B "$box/stock_budget.py" "$out" "$BODY_END" record "$ts" 124
      break
    fi
    (( budget_rc == 0 ))
    test "$(cat "$out/$entry/exit-code.txt")" = 0
    "${dk[@]}" logs "$name" > "$out/$entry/driver.log" 2>&1
  else
    "${dk[@]}" start -a "$name" > "$out/$entry/driver.log" 2>&1
  fi
  test "$("${dk[@]}" inspect --format '{{.State.ExitCode}}' "$name")" -eq 0
  "${dk[@]}" rm "$name" >/dev/null
  owned=0
  cache_after
  active_cache_log=
  (cd "$out/$entry" && sha256sum -c capture.sha256)
  if [[ $arm == E ]]; then
    python3 -B -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["replay_status"]=="COMPLETE" and len(r["replay"])==2' "$out/$entry/arm.json"
  fi
  # Only finalized files are ready for the live off-node copy.
  sync -f "$out"
  date -u +%s > "$out/$entry/READY"
  if [[ $arm == stock ]]; then python3 -B "$box/stock_budget.py" "$out" "$BODY_END" record "$ts" 0; fi
done
test -f "$out/trace-E/READY" && test -f "$out/trace-B/READY" && test -f "$out/stock.json"
sync -f "$out"
echo CAPTURES_DURABLE
