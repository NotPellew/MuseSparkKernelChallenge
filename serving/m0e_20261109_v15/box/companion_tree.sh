#!/usr/bin/env bash
# REPORT ONLY (v15; Sol's re-check of v14, finding 2): the companion's own copy of the patched tree, built AFTER both
# verdicts are written and the mandatory cleanup is done, by exactly the launcher's steps (box/run_m0e.sh section 2):
# serving/sglang's python/sglang, the three a55ab7d5 originals restored, every file a55ab7d5 does not have removed, its
# symlinks recreated, the exact a55ab7d5 file list required, the originals' md5s, `git apply` of this packet's patch, and
# manifest/tree_m0e.md5. So it is the same tree, for the same patch bytes, as the one stages 2b and 3 used. Run by
# box/report_only.sh under ONE `timeout --signal=KILL` (its process group, children included) inside the companion's
# single deadline; prints nothing on success, exits nonzero on any failure.
#   bash box/companion_tree.sh <empty dir> <receipt dir>      (from the repo root)
set -euo pipefail
M0E="serving/m0e_20261109_v15"
REPO="$(pwd)"
CTREE="$1"; OUT="$2"
[[ -d "$CTREE" && -z "$(ls -A "$CTREE")" ]] || { echo "want an empty directory: $CTREE" >&2; exit 2; }
mkdir -p "$CTREE/python"
cp -r serving/sglang/python/sglang "$CTREE/python/"
while read -r _ f; do cp "$M0E/manifest/base_a55ab7d5/$f" "$CTREE/$f"; done < "$M0E/manifest/base_a55ab7d5.md5"
find "$CTREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$CTREE/##" | LC_ALL=C sort > "$OUT/tree_files_copied.txt"
LC_ALL=C comm -23 "$OUT/tree_files_copied.txt" "$M0E/manifest/a55ab7d5_files.txt" > "$OUT/tree_files_removed.txt"
while read -r f; do rm -f "$CTREE/$f"; done < "$OUT/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$CTREE/$f" && "$(readlink "$CTREE/$f")" == "$target" ]] || { rm -rf "$CTREE/$f"; ln -s "$target" "$CTREE/$f"; }; done < "$M0E/manifest/a55ab7d5_symlinks.tsv"
find "$CTREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$CTREE/##" | LC_ALL=C sort > "$OUT/tree_files_before_patch.txt"
cmp -s "$OUT/tree_files_before_patch.txt" "$M0E/manifest/a55ab7d5_files.txt" || { echo "the copy's file list is not a55ab7d5's" >&2; exit 3; }
( cd "$CTREE" && md5sum -c --quiet "$REPO/$M0E/manifest/base_a55ab7d5.md5" ) || { echo "base originals differ" >&2; exit 3; }
( cd "$CTREE" && git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "the patch does not apply" >&2; exit 3; }
( cd "$CTREE" && md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "the copy differs from tree_m0e.md5" >&2; exit 3; }
md5sum "$M0E/patch.diff" | awk '{print $1}' > "$OUT/tree_patch_md5.txt"
