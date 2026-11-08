#!/usr/bin/env bash
# Verification of the finalized patch (CPU only, -B, CUDA_VISIBLE_DEVICES empty). Logs: serving/m0e_final_20261108/checks/.
# v12 and the H200 results are only read. The v12 tests that write into their own tests/out/ run from a private copy of
# the v12 packet inside a scratch "repo view" (every other repo entry a symlink), so v12's files are never written.
set -u
REPO=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
cd $REPO
export CUDA_VISIBLE_DEVICES=
V12=serving/m0e_20261105_v12; F=serving/m0e_final_20261108; C=$F/checks; mkdir -p $C
S=$C/summary.tsv; : > $S
SEL=python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
TP="$(mktemp -d "$DEV_JOB_SCRATCH/tree_pre.XXXXXX")"; TF="$(mktemp -d "$DEV_JOB_SCRATCH/tree_final.XXXXXX")"
row() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> $S; }
echo "# start $(date -u)" >> $S
# (a) the patch-file diff against 6afbe2f6
diff $V12/patch.diff $F/patch.diff > $C/patch_vs_6afbe2f6.diff; row patch_diff "$?" "$(grep -c '^[<>]' $C/patch_vs_6afbe2f6.diff) changed lines"
# (d) both patches apply to a55ab7d5 (make_tree.sh: git archive of the touched base files + git apply --whitespace=error-all)
{ bash $V12/tests/make_tree.sh "$TP" $REPO/$V12/patch.diff; echo "pre rc=$?"; bash $V12/tests/make_tree.sh "$TF" $REPO/$F/patch.diff; echo "final rc=$?"; } > $C/make_tree.log 2>&1
row make_tree "$(grep -c ' rc=0' $C/make_tree.log)/2 rc=0" "$(tr '\n' ' ' < $C/make_tree.log)"
# the source-level difference between the two applied trees
(cd "$DEV_JOB_SCRATCH" && diff -r "$(basename $TP)" "$(basename $TF)") > $C/tree_pre_vs_final.diff 2>&1
row tree_diff "-" "$(grep -c '^[<>]' $C/tree_pre_vs_final.diff) changed lines; files: $(grep -c '^diff ' $C/tree_pre_vs_final.diff)"
# the recomputed index line names the final selftest.py's git blob id
row blob_id "-" "final selftest.py blob $(git hash-object $TF/$SEL | cut -c1-7); patch index $(grep -o 'index 0000000..762c15b' $F/patch.diff); pre blob $(git hash-object $TP/$SEL | cut -c1-7)"
# (b) the written values equal Part A's bounds bit for bit, read back from the APPLIED tree's source (AST, no import)
python3 -I -B - "$TF/$SEL" > $C/bounds_bitexact.log 2>&1 <<'PY'
import ast, json, sys
src = open(sys.argv[1]).read()
node = [n for n in ast.parse(src).body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "SMALL_BLOCK_BOUNDS"]
art = json.load(open("h200/results/m0e_20261108T210612Z/raw_results/10_part_a/small_bounds.json"))
want = (art["bias"]["bound"], art["excess"]["bound"])
got = ast.literal_eval(node[0].value) if len(node) == 1 else None
ok = (len(node) == 1 and isinstance(got, tuple) and len(got) == 2 and all(type(g) is float for g in got) and got == want
      and [g.hex() for g in got] == [w.hex() for w in want] and src.count("SMALL_BLOCK_BOUNDS: Optional[tuple] =") == 1)
print(json.dumps({"assignments": len(node), "got": got, "want": want, "got_hex": [g.hex() for g in got] if got else None,
                  "want_hex": [w.hex() for w in want], "BITEXACT": ok}, indent=1))
sys.exit(0 if ok else 1)
PY
row bounds_bitexact "$?" "$(grep -o '"BITEXACT": [a-z]*' $C/bounds_bitexact.log)"
# (c) check_patch: selftest, then the final patch under the 409,600 B limit
{ echo "# $(date -u)"; python3 -I -B serving/tools/check_patch.py --selftest; echo "selftest rc=$?"; python3 -I -B serving/tools/check_patch.py $F/patch.diff; echo "check_patch rc=$?"; } > $C/check_patch.log 2>&1
row check_patch "$(grep -c 'rc=0' $C/check_patch.log)/2 rc=0" "$(grep -E '^selftest:|^result|^size' $C/check_patch.log | tr -s ' ' | tr '\n' ' ')"
# (e) device code: the CUDA must not change
.venv/bin/python -I -B $V12/tests/prove_device_code.py --tree "$TF" --out $C/device_code_proof.json > $C/prove_device_code.log 2>&1
row prove_device_code "$?" "$(grep -o '"verdict": "[A-Z]*"' $C/prove_device_code.log | head -1)"
# (f) v12's CPU fixtures, dry run and schema check on the FINAL tree, from a private copy of v12 in a scratch repo view
RV="$(mktemp -d "$DEV_JOB_SCRATCH/repo_view.XXXXXX")"; mkdir -p "$RV/serving"
for e in $(ls -A $REPO); do [ "$e" = serving ] || ln -s "$REPO/$e" "$RV/$e"; done
for e in $(ls -A $REPO/serving); do [ "$e" = m0e_20261105_v12 ] || ln -s "$REPO/serving/$e" "$RV/serving/$e"; done
cp -a $REPO/$V12 "$RV/serving/"
(cd "$RV/serving/m0e_20261105_v12" && md5sum -c MD5SUMS_m0e > /dev/null 2>&1) && row repo_view_copy 0 "the copy matches v12's MD5SUMS" || row repo_view_copy 1 "copy differs"
P="$RV/serving/m0e_20261105_v12"
rm -f $P/tests/out/fixtures_cpu.json $P/tests/out/dryrun_probe_cpu.json   # in the private copy: no stale output can be read
env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B $P/tests/fixtures_cpu.py --tree "$TF" > $C/fixtures_cpu_final_tree.log 2>&1
row fixtures_cpu "$?" "$(grep -aE 'M0E_FIXTURES' $C/fixtures_cpu_final_tree.log | cut -c1-80)"
[ -f $P/tests/out/fixtures_cpu.json ] && cp $P/tests/out/fixtures_cpu.json $C/fixtures_cpu_final_tree.json
env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B $P/tests/dryrun_probe_cpu.py --tree "$TF" > $C/dryrun_probe_cpu_final_tree.log 2>&1
row dryrun_probe_cpu "$?" "$(grep -aE 'DRYRUN' $C/dryrun_probe_cpu_final_tree.log | tail -1 | cut -c1-120)"
[ -f $P/tests/out/dryrun_probe_cpu.json ] && cp $P/tests/out/dryrun_probe_cpu.json $C/dryrun_probe_cpu_final_tree.json
python3 -I -B $P/tests/schema_vs_dryrun.py > $C/schema_vs_dryrun_final_tree.log 2>&1
row schema_vs_dryrun "$?" "$(grep -aE '[0-9]+/[0-9]+ OK' $C/schema_vs_dryrun_final_tree.log | tail -1)"
# the finalizer's own tests (they use temp dirs only)
.venv/bin/python -I -B $V12/tests/test_finalizer.py > $C/test_finalizer.log 2>&1
row test_finalizer "$?" "$(grep -aE '[0-9]+/[0-9]+ OK' $C/test_finalizer.log | tail -1)"
echo "# done $(date -u)" >> $S
echo "# pycache or pyc in v12 or the final dir: $(find $V12 $F -name __pycache__ -o -name '*.pyc' | wc -l)" >> $S
cp $S "$DEV_JOB_ARTIFACTS/"
