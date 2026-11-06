bounded 120 cp -r serving/sglang/python/sglang "$TREE/python/"
# v3 fix (inherited v2 launcher bug): serving/sglang's working tree, which the session syncs, still carries the M0d overlay
# (environ.py, muse_spark_fp4_moe.py, quantization/muse_spark_nvfp4_moe.py modified; moe/muse_spark_fast_moe.py added; git
# status 2026-11-06) and sglang_base_tree.md5 deliberately omits those files. Restore the pinned a55ab7d5 originals, drop
# M0d's module, and require the exact a55ab7d5 file list before the patch is applied.
# The box's copy also keeps files of earlier syncs (rsync never deletes) and lacks a55ab7d5's one symlink (never synced):
# remove every file a55ab7d5 does not have, recreate its symlinks, then the list must be exact.
while read -r _ f; do cp "$M0E/manifest/base_a55ab7d5/$f" "$TREE/$f"; done < "$M0E/manifest/base_a55ab7d5.md5"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_copied.txt"
LC_ALL=C comm -23 "$RESULTS/tree_files_copied.txt" "$M0E/manifest/a55ab7d5_files.txt" > "$RESULTS/tree_files_removed.txt"
while read -r f; do rm -f "$TREE/$f"; done < "$RESULTS/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$TREE/$f" ]] || { rm -rf "$TREE/$f"; ln -s "$target" "$TREE/$f"; }; done < "$M0E/manifest/a55ab7d5_symlinks.tsv"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_before_patch.txt"
cmp -s "$RESULTS/tree_files_before_patch.txt" "$M0E/manifest/a55ab7d5_files.txt" \
  || { echo "[m0e] the base tree's file list is not a55ab7d5's (manifest/a55ab7d5_files.txt)" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/base_a55ab7d5.md5" ) || { echo "[m0e] base originals differ" >&2; exit 2; }
( cd "$TREE" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "[m0e] the M0e patch does not apply to the base" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "[m0e] the patched tree differs from manifest/tree_m0e.md5" >&2; exit 2; }
cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"
