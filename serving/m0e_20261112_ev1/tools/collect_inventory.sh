#!/usr/bin/env bash
# The companion case inventories, by pytest collection in the judge image (CPU, --network none), exactly as the box runs
# pytest (cwd = the tree, rootdir = its test/ by test/pytest.ini, the same paths and -k):
#   bash serving/m0e_20261112_ev1/tools/collect_inventory.sh TREE OUTDIR
# TREE: the v2c tree (python/sglang) with this packet's companion/test copied in as test/ (tests/make_tree.sh + the copy).
# Writes OUTDIR/companion_{gpu,cpu,nc}_cases.txt: one node id per line (rootdir-relative), pytest's collection order.
# The packet's manifest/companion_*_cases.txt must equal these (tools/run_tests_ev1.sh, suite inventory).
set -euo pipefail
TREE="$1"; OUT="$2"
IMG=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
HERE="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../box/companion_args.sh
source "$HERE/box/companion_args.sh"
mkdir -p "$OUT"; chmod 777 "$OUT"
collect() {  # NAME ARGS...
  local n="$1"; shift
  timeout -s KILL 300 docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH="$TREE/python" -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -v "$TREE:$TREE:ro" -v "$OUT:$OUT" -w "$TREE" "$IMG" \
    python3 -m pytest --collect-only -q -p no:cacheprovider "$@" > "$OUT/$n.collect.log" 2>&1 || true
  grep -E '^registered/[^ ]+::' "$OUT/$n.collect.log" > "$OUT/companion_${n}_cases.txt" || true
  echo "$n: $(wc -l < "$OUT/companion_${n}_cases.txt") cases ($(tail -1 "$OUT/$n.collect.log" | tr -d '\r' | cut -c1-80))"
}
collect gpu "${COMP_GPU_ARGS[@]}"
collect cpu "${COMP_CPU_ARGS[@]}"
collect nc "${COMP_NC_ARGS[@]}"
