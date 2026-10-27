#!/usr/bin/env bash
# Runs where the experiments run (inside the judge container, or directly on an image-pod / bare box):
# container-side setup, then the checkpointed runner, then the tarball. Called by go.sh.
# usage: bash h200/inside.sh STAMP DEADLINE_EPOCH [run_all args...]
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$1"; DEADLINE="$2"; shift 2
export PY="${PY:-python3}"
cd "$(dirname "$H200")" || exit 1
echo "[inside $(date -u +%H:%M:%S)] python=$($PY -c 'import sys; print(sys.executable)') stamp=$STAMP"
# persistent torch-extension cache (go.sh docker mode): a build killed by a timeout / stop leaves a `lock` file that
# would make the next build of that extension wait forever. Nothing builds yet at this point, so every lock is stale.
if [[ -n "${TORCH_EXTENSIONS_DIR:-}" && -d "$TORCH_EXTENSIONS_DIR" ]]; then
  n=$(find "$TORCH_EXTENSIONS_DIR" -maxdepth 3 -name lock -type f 2>/dev/null | wc -l)
  find "$TORCH_EXTENSIONS_DIR" -maxdepth 3 -name lock -type f -delete 2>/dev/null
  echo "[inside] compile caches: TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-default} TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR ($n stale locks removed)"
fi
# persistent TMPDIR (go.sh docker mode: /okc_cache/tmp on the host disk): load_inline build dirs live there too, so
# drop their stale locks the same way (and sandboxes a SIGKILLed replica left behind)
if [[ -n "${TMPDIR:-}" && "$TMPDIR" == /okc_cache/* && -d "$TMPDIR" ]]; then
  n=$(find "$TMPDIR" -mindepth 2 -maxdepth 3 -name lock -type f 2>/dev/null | wc -l)
  find "$TMPDIR" -mindepth 2 -maxdepth 3 -name lock -type f -delete 2>/dev/null
  find "$TMPDIR" -mindepth 1 -maxdepth 1 -type d -name 'okc_replica_*' -mmin +5 -exec rm -rf {} + 2>/dev/null
  echo "[inside] TMPDIR=$TMPDIR ($(du -sh "$TMPDIR" 2>/dev/null | cut -f1)); $n stale build locks removed"
fi
# ~/.cache (FlashInfer / DeepGEMM / other JIT caches): not mounted over (that would hide what the image ships); copy
# the files earlier runs added back in (no overwrite of image files), and at the end copy out what this run added
MARK=""
if [[ -n "${OKC_HOME_CACHE:-}" && -d "$OKC_HOME_CACHE" ]]; then
  mkdir -p "$HOME/.cache"
  cp -a -n "$OKC_HOME_CACHE/." "$HOME/.cache/" 2>/dev/null || true
  MARK="$(mktemp)"
  echo "[inside] ~/.cache: restored $(du -sh "$OKC_HOME_CACHE" 2>/dev/null | cut -f1) from $OKC_HOME_CACHE"
fi
save_home_cache() {
  [[ -n "$MARK" && -f "$MARK" ]] || return 0
  local n
  n=$(cd "$HOME/.cache" && find . -type f -newer "$MARK" -size -2G 2>/dev/null | wc -l)
  (cd "$HOME/.cache" && find . -type f -newer "$MARK" -size -2G -print0 2>/dev/null \
     | xargs -0 -r cp -a --parents -t "$OKC_HOME_CACHE/" 2>/dev/null) || true
  echo "[inside] ~/.cache: $n new files saved to $OKC_HOME_CACHE"
  rm -f "$MARK"; MARK=""
}
trap save_home_cache EXIT
bash "$H200/setup.sh" --stamp "$STAMP" --container
"$PY" "$H200/run_all.py" --stamp "$STAMP" --deadline "$DEADLINE" --py "$PY" "$@"
rc=$?
save_home_cache
bash "$H200/collect.sh" --stamp "$STAMP"
exit $rc
