#!/usr/bin/env bash
# The report-only job's ONE tree (PREREG.md section 3): built by exactly the main job's launcher steps
# (serving/m0e_20261109_v16/box/run_m0e.sh section 2, the same as v15's box/companion_tree.sh): serving/sglang's
# python/sglang, the three a55ab7d5 originals restored, every file a55ab7d5 does not have removed, its symlinks recreated,
# the exact a55ab7d5 file list required, the originals' md5s, `git apply` of this packet's patch (8c74d628), then
# manifest/tree_m0e.md5. Then the companion's 8 test files (companion/, its MD5SUMS f5d92aed...) and a55ab7d5's
# test/pytest.ini (manifest/a55ab7d5_test_pytest.ini) are installed at their SGLang paths and their md5s required. Both
# containers mount this tree read only. Run by box/ro_lib.sh ro_tree under ONE `timeout --signal=KILL` (its process group,
# children included) inside the setup deadline; prints nothing on success, exits nonzero on any failure.
#   bash serving/m0e_reportonly_20261109_v2/box/ro_tree.sh <empty dir> <receipt dir>      (from the repo root)
set -euo pipefail
PK="serving/m0e_reportonly_20261109_v2"
REPO="$(pwd)"
TREE="$1"; OUT="$2"
[[ -d "$TREE" && -z "$(ls -A "$TREE")" ]] || { echo "want an empty directory: $TREE" >&2; exit 2; }
mkdir -p "$TREE/python"
cp -r serving/sglang/python/sglang "$TREE/python/"
while read -r _ f; do cp "$PK/manifest/base_a55ab7d5/$f" "$TREE/$f"; done < "$PK/manifest/base_a55ab7d5.md5"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$OUT/tree_files_copied.txt"
LC_ALL=C comm -23 "$OUT/tree_files_copied.txt" "$PK/manifest/a55ab7d5_files.txt" > "$OUT/tree_files_removed.txt"
while read -r f; do rm -f "$TREE/$f"; done < "$OUT/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$TREE/$f" && "$(readlink "$TREE/$f")" == "$target" ]] || { rm -rf "$TREE/$f"; ln -s "$target" "$TREE/$f"; }; done < "$PK/manifest/a55ab7d5_symlinks.tsv"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$OUT/tree_files_before_patch.txt"
cmp -s "$OUT/tree_files_before_patch.txt" "$PK/manifest/a55ab7d5_files.txt" || { echo "the tree's file list is not a55ab7d5's" >&2; exit 3; }
( cd "$TREE" && md5sum -c --quiet "$REPO/$PK/manifest/base_a55ab7d5.md5" ) || { echo "base originals differ" >&2; exit 3; }
( cd "$TREE" && git apply --whitespace=error-all "$REPO/$PK/patch.diff" ) || { echo "the patch does not apply" >&2; exit 3; }
( cd "$TREE" && md5sum -c --quiet "$REPO/$PK/manifest/tree_m0e.md5" ) || { echo "the patched tree differs from tree_m0e.md5" >&2; exit 3; }
( cd "$PK/companion" && find test -type f | LC_ALL=C sort ) > "$OUT/test_files.txt"
[[ "$(wc -l < "$OUT/test_files.txt")" == 8 ]] || { echo "want the companion's 8 test files" >&2; exit 4; }
while read -r f; do
  [[ ! -e "$TREE/$f" ]] || { echo "would overwrite a tree file: $f" >&2; exit 4; }
  install -D -m 0644 "$PK/companion/$f" "$TREE/$f"
done < "$OUT/test_files.txt"
[[ ! -e "$TREE/test/pytest.ini" ]] || { echo "would overwrite test/pytest.ini" >&2; exit 4; }
install -D -m 0644 "$PK/manifest/a55ab7d5_test_pytest.ini" "$TREE/test/pytest.ini"
( cd "$TREE" && md5sum -c --quiet "$REPO/$PK/manifest/tree_tests.md5" ) || { echo "the installed test files differ from manifest/tree_tests.md5" >&2; exit 4; }
chmod -R a+rX "$TREE"
md5sum "$PK/patch.diff" | awk '{print $1}' > "$OUT/tree_patch_md5.txt"
