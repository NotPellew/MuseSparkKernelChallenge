#!/usr/bin/env bash
# v9: the full run (run_suites_v9.sh, 14:55:57-15:08:29 UTC) found one ruff F401 (an unused `import stat` in the new
# tests/test_d_interleave.py). That line was removed; no other packet byte changed (code md5 snapshots before and after).
# No other suite imports or reads that file, so the suites that do are rerun on the final bytes: the file itself on v9
# and on v8 (fail-first), the syntax check and ruff. Appends to suite_summary.tsv.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
P=serving/m0e_20261105_v9; O=$P/tests/out; S=$O/suite_summary.tsv; F=$O/fail_first
export CUDA_VISIBLE_DEVICES=
run() { local name="$1"; shift; local t0=$(date +%s); { echo "# $(date -u) | $*"; "$@"; } > "$O/$name.log" 2>&1; local rc=$?
        printf '%s\t%s\t%ss\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(grep -aE '[0-9]+/[0-9]+ OK' "$O/$name.log" | tail -1 | cut -c1-200)" >> $S; cp "$O/$name.log" "$DEV_JOB_ARTIFACTS/"; }
echo "# rerun after the ruff fix $(date -u): md5 $(md5sum $P/tests/test_d_interleave.py | cut -c1-32) tests/test_d_interleave.py" >> $S
run test_d_interleave python3 -I -B $P/tests/test_d_interleave.py
run ff_interleave_on_v8 env M0E_GUARD_IMPL=v8 python3 -I -B $P/tests/test_d_interleave.py
cp $O/ff_interleave_on_v8.log $F/F9_test_d_interleave_on_v8.log
{ echo "# $(date -u) bash -n"; for f in $(find $P -name '*.sh' ! -path '*/tests/out/*' | sort); do bash -n "$f" && echo "ok $f" || echo "FAIL $f"; done;
  echo "# ast.parse"; python3 -I -B -c "import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('ast.parse ok', len(sys.argv)-1)" $(find $P -name '*.py' ! -path '*/tests/out/*' | sort); } > $O/syntax.log 2>&1
printf 'syntax\t%s\t-\t%s\n' "$(grep -c '^FAIL' $O/syntax.log) bash-n failures" "$(grep -c '^ok ' $O/syntax.log) sh ok; $(grep 'ast.parse ok' $O/syntax.log)" >> $S
R=/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff
{ echo "# $(date -u) $($R --version) check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out"; cd $P && $R check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out . ; echo "ruff rc=$?"; cd - > /dev/null; } > $O/ruff.log 2>&1
printf 'ruff\t%s\t-\t%s\n' "$(grep -o 'ruff rc=[0-9]*' $O/ruff.log)" "$(grep -E 'All checks passed|Found' $O/ruff.log | tail -1)" >> $S
echo "# rerun done $(date -u)" >> $S
echo "# pycache or pyc in the packet after the rerun: $(find $P -name __pycache__ -o -name '*.pyc' | wc -l)" >> $S; cp $S "$DEV_JOB_ARTIFACTS/"
