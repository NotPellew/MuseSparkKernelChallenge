#!/usr/bin/env bash
# One tarball of a run's results (+ the SGLang timing cache) and the command to download it.
# usage: bash h200/collect.sh [--stamp S|latest] [--quiet] [--full]
#   --full also packs compile caches and nsys .sqlite files (normally excluded: big, regenerable)
# Output: h200/results/okc_h200_<stamp>.tar.gz (atomically replaced, so a partial tarball is never left behind)
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="latest" QUIET=0 FULL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stamp) STAMP="$2"; shift 2 ;;
    --quiet) QUIET=1; shift ;;
    --full) FULL=1; shift ;;
    *) echo "collect.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
cd "$H200/results" || exit 1
if [[ "$STAMP" == latest ]]; then
  STAMP="$(ls -1dt 20*/ 2>/dev/null | head -1 | tr -d /)"
  [[ -n "$STAMP" ]] || { echo "collect.sh: no results yet"; exit 1; }
fi
[[ -d "$STAMP" ]] || { echo "collect.sh: no results/$STAMP"; exit 1; }
OUT="$H200/results/okc_h200_${STAMP}.tar.gz"
EXC=()
if [[ $FULL == 0 ]]; then EXC=(--exclude='*.cache' --exclude='*.sqlite' --exclude='triton_cache' --exclude='torch_ext'); fi
ITEMS=("$STAMP")
[[ -d baseline_cache ]] && ITEMS+=(baseline_cache)
tar -czf "$OUT.tmp" "${EXC[@]}" "${ITEMS[@]}" 2>/dev/null
mv -f "$OUT.tmp" "$OUT"
if [[ $QUIET == 0 ]]; then
  SIZE="$(du -h "$OUT" | cut -f1)"
  echo "collect.sh: $OUT ($SIZE)"
  USER_="$(id -un)"
  HOST_="<host>" PORT_="22"
  if [[ -n "${SSH_CONNECTION:-}" ]]; then read -r _ _ HOST_ PORT_ <<<"$SSH_CONNECTION"; fi
  echo "download (run on your machine; use the provider's public IP/port if the one below is internal):"
  echo "  scp -P $PORT_ $USER_@$HOST_:$OUT ."
  echo "  # or: rsync -az -e 'ssh -p $PORT_' $USER_@$HOST_:$H200/results/ ./h200/results/rental/"
fi
