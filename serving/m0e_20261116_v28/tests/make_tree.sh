#!/usr/bin/env bash
# Build a scratch tree: a FULL git archive of SGLang 297e54fd (v0.5.23) + this patch, applied with
# git apply --whitespace=error-all (after --check). Refuses unless the patch touches exactly the expected files: the
# paths of a tree md5 list (v26: given as the third argument, default this packet's manifest/tree_m0e.md5), each one
# modified if 297e54fd has it (manifest/base_297e54fd.md5) and new otherwise (v2-v25 named v2d's 3 + 11 files here).
#   SGL_REPO=<git repo that has commit 297e54fd> \
#     bash serving/m0e_20261116_v28/tests/make_tree.sh <empty dir> [patch] [tree md5 list]   (prints nothing on success)
set -euo pipefail
BASE=297e54fd105e974cdf401e5b4d20253a22c16f90
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$1"; PATCH="$(realpath "${2:-$REPO/serving/m0e_20261116_v28/patch.diff}")"
LIST="$(realpath "${3:-$REPO/serving/m0e_20261116_v28/manifest/tree_m0e.md5}")"
BASEMD5="$REPO/serving/m0e_20261116_v28/manifest/base_297e54fd.md5"
[ -d "$OUT" ] && [ -z "$(ls -A "$OUT")" ] || { echo "want an empty directory: $OUT" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo that has commit $BASE}"
[ "$(git -C "$SGL_REPO" rev-parse "$BASE^{commit}")" = "$BASE" ] || { echo "SGL_REPO lacks $BASE" >&2; exit 2; }
want="$(cut -d' ' -f3- "$LIST" | LC_ALL=C sort)"
[ -n "$want" ] || { echo "empty tree list: $LIST" >&2; exit 2; }
MODIFIED="$(LC_ALL=C comm -12 <(printf '%s\n' "$want") <(cut -d' ' -f3- "$BASEMD5" | LC_ALL=C sort))"
ADDED="$(LC_ALL=C comm -23 <(printf '%s\n' "$want") <(cut -d' ' -f3- "$BASEMD5" | LC_ALL=C sort))"
git -C "$SGL_REPO" archive "$BASE" | tar -x -C "$OUT"
cd "$OUT"
got="$(git apply --numstat "$PATCH" | cut -f3 | LC_ALL=C sort)"
[ "$got" = "$want" ] || { echo "patch touches other files than expected:"; diff <(echo "$want") <(echo "$got") || true; exit 3; } >&2
for f in $MODIFIED; do [ -f "$f" ] || { echo "base file missing in $BASE: $f" >&2; exit 3; }; done
for f in $ADDED; do [ ! -e "$f" ] || { echo "new file already in $BASE: $f" >&2; exit 3; }; done
git apply --check --whitespace=error-all "$PATCH"
git apply --whitespace=error-all "$PATCH"
