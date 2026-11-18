#!/usr/bin/env bash
# Internal entry point, always bounded by run.sh. T3 owns VM stop on every exit.
set -Eeuo pipefail
repo=$1
out=$2
budget=$3
box=serving/m0e_v2i_20261118/C/box2
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
work=$(mktemp -d /var/tmp/m0ec2.XXXXXXXX)
cname="m0ec2-${work##*.}"
docker=(docker)
timeout 15 docker info >/dev/null 2>&1 || docker=(sudo -n docker)
priv=(sudo -n)
(( EUID != 0 )) || priv=()
made=0
locked=0
cleanup() {
    rc=$?
    trap - EXIT TERM INT
    if (( made )); then
        timeout 20 "${docker[@]}" rm -f "$cname" >/dev/null 2>&1 || rc=3
    fi
    if (( locked )); then
        timeout 10 "${priv[@]}" nvidia-smi -i 0 -rgc >/dev/null || rc=3
    fi
    if [[ "$work" =~ ^/var/tmp/m0ec2\.[a-zA-Z0-9]{8}$ ]]; then
        timeout 20 "${priv[@]}" rm -rf -- "$work" || rc=3
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 3' TERM INT
cd "$repo"
mkdir -p "$work/io" "$work/data" "$work/fetch"
test "$(nvidia-smi -L | wc -l)" -eq 1
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H200
nvidia-smi -i 0 --query-supported-clocks=mem,gr --format=csv,noheader,nounits > "$out/supported.csv"
sm=$(python3 -B - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
steps=[tuple(map(int, ln.split(","))) for ln in (p/"supported.csv").read_text().splitlines()]
mem=max(m for m,_ in steps)
clock=max(c for m,c in steps if m == mem and c <= 1320)
(p/"clock.json").write_text(json.dumps([clock,mem]))
print(clock)
PY
)
locked=1
"${priv[@]}" nvidia-smi -i 0 -lgc "$sm,$sm"
# Official LFS size/digest, pinned mirror revision and byte ranges are all
# verified by the pre-existing public, unauthenticated range fetcher.
python3 -I "$box/slice_plan.py" "$work/plan.json"
timeout 360 python3 -I serving/m0_20261104_realprobe/box/hfrange.py fetch \
    --plan "$work/plan.json" --manifest serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json \
    --scratch "$work/data" --state-dir "$work/fetch" --cap-bytes 1300000000 \
    --deadline-epoch "$(( $(date +%s) + 350 ))" --workers 6 --rps 6
cp "$work/fetch/fetch_state.json" "$out/fetch.json"
if ! "${docker[@]}" image inspect "$image" >/dev/null 2>&1; then
    timeout 420 "${docker[@]}" pull "$image"
fi
id=$("${docker[@]}" image inspect --format '{{.Id}}' "$image")
[[ "$id" == sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152 ]]
made=1
"${docker[@]}" run -d --name "$cname" --gpus device=0 --ipc=host --network none --pull=never \
    -v "$repo:/repo:ro" -v "$work:/work" -v "$out:/evidence" -w /repo \
    -e B_WORK=/work -e B_OUT=/evidence -e RP_EXT_SCRATCH=/work/data -e RP_SCRATCH=/work/data -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=4 -e MAX_JOBS=4 -e SGLANG_JIT_CACHE_DIR=/work/jit \
    "$image" sleep "$budget" >/dev/null
ex=("${docker[@]}" exec "$cname")
"${ex[@]}" python3 -B "$box/setup.py"
probe() {
    local mode=$1 arm=$2 tag=$3
    shift 3
    local -a args=()
    if [[ "$mode" == profile ]]; then
        args=(nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi \
              --capture-range-end=stop -o "/evidence/$tag" --)
    fi
    "${ex[@]}" env PYTHONPATH="/work/trees/$arm/python" TORCH_EXTENSIONS_DIR="/work/ext/$arm" \
        "${args[@]}" python3 -B -u "$box/probe.py" "$mode" "$arm" "$tag" "$@" > "$out/$tag.log" 2>&1
    if [[ "$mode" == profile ]]; then
        "${ex[@]}" nsys export --type sqlite -o "/evidence/$tag.sqlite" "/evidence/$tag.nsys-rep"
    fi
}
probe stock stock stock
for arm in A C B; do probe warm "$arm" "warm-$arm"; done
: > "$out/order.txt"
# Every side is a fresh process on its own tree (C is renamed A with its own bank and extension).
for block in 0 1 2 3 4 5; do
    arms=$(python3 -B - "$box" "$block" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
from spec import ORDERS
print(ORDERS[int(sys.argv[2])])
PY
)
    for arm in $arms; do
        tag="b$block-$arm"
        echo "$tag" >> "$out/order.txt"
        probe time "$arm" "$tag"
    done
done
# The synchronized A/C references and queued B diagnostic run after clean timing.
for arm in A C B; do
    cap=180
    [[ "$arm" != B ]] || cap=480
    "${ex[@]}" env PYTHONPATH="/work/trees/$arm/python" TORCH_EXTENSIONS_DIR="/work/ext/$arm" \
        timeout --signal=TERM --kill-after=10s "${cap}s" python3 -B -u "$box/soak.py" "$arm" > "$out/soak-$arm.log" 2>&1
done
for entry in A-8192 B-8192 B-16384 A-16384; do
    probe profile "${entry%-*}" "trace-$entry" --size "${entry#*-}"
done
"${ex[@]}" python3 -B "$box/score.py" /evidence

