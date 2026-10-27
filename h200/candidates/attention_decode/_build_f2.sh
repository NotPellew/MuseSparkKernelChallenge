#!/usr/bin/env bash
# Build F2 = cand_r2d.py frozen with the [table] / [rr] lines of its okc check log (job 6a246b9cfc5f4113), check it
# locally, then pin it as h200/candidates/attention_decode/05_r2d_frozen.py (the manifest makes it the Saturday /
# Sunday lead automatically when it exists). Local machine only (uses dev/gpurun; the 5070 Ti has no FA3, so the
# H200 routes are checked through test_frozen.py's mock FA3).
#
# usage: bash h200/candidates/attention_decode/_build_f2.sh [--log LOG] [--out OUT] [-- freeze2 args...]
#   --log  default: newest problems/attention_decode/profiles/cand_r2d.*.log (appears when okc status fetched it)
#   --out  default: h200/candidates/attention_decode/05_r2d_frozen.py
#   freeze2 args, e.g. -- --rr 'sB32L1=2' --override 'sB32L1=c1/c256/st2/g16/k0'   (Saturday S2 winners)
# Same tool for the Sunday refreeze of r2c: --src cand_r2c.py --log <check C log> --out .../30_r2c_frozen_v2.py -- ...
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PD="$REPO/problems/attention_decode"
PY="$REPO/.venv-judge/bin/python"
SRC="cand_r2d.py" LOG="" OUT="$HERE/05_r2d_frozen.py" EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC="$2"; shift 2 ;;
    --log) LOG="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$LOG" ]]; then
  LOG="$(ls -t "$PD"/profiles/cand_r2d.*.log 2>/dev/null | head -1 || true)"
  [[ -n "$LOG" ]] || { echo "no cand_r2d.*.log yet: run 'okc status 6a246b9cfc5f4113 --json' once the check is done"; exit 3; }
fi
LOG="$(realpath "$LOG")"
grep -q '^\[table\]' "$LOG" || { echo "$LOG has no [table] line (sweep failed?)"; exit 1; }
TMP="$(mktemp -d /tmp/okc_ad_f2.XXXX)"
NAME="$(basename "$OUT")"
cd "$PD"   # the track dir is read-only for us: no bytecode, outputs go to $TMP
export PYTHONDONTWRITEBYTECODE=1
OKC_NOLOCK=1 "$REPO/dev/gpurun" "$PY" freeze2.py "$SRC" "$LOG" "$TMP/$NAME" "${EXTRA[@]}"
"$REPO/dev/gpurun" "$PY" test_frozen.py "$TMP/$NAME" | tail -1
"$REPO/dev/gpurun" "$PY" test_r2.py "$TMP/$NAME" --force none --set all | tail -1   # mock FA3 incl. the 128-dim view
"$REPO/dev/gpurun" "$PY" harness_ad.py "$TMP/$NAME" --set tests --graph | tail -1
cp "$TMP/$NAME" "$OUT"
SHA="$(sha256sum "$OUT" | cut -d' ' -f1)"
[[ "$(dirname "$(realpath "$OUT")")" == "$HERE" ]] && printf '| %s | freeze2.py %s + %s %s | %s | built %s UTC, local checks passed |\n' "$NAME" "$SRC" "$(basename "$LOG")" \
  "${EXTRA[*]:-}" "$SHA" "$(date -u +%H:%M)" >>"$HERE/PINNED.md"
echo "pinned $OUT  sha256 $SHA"
