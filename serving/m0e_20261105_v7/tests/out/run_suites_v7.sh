#!/usr/bin/env bash
# v7 final-bytes suites, one at a time, CPU only (CUDA_VISIBLE_DEVICES empty). Logs: <v7>/tests/out/<suite>.log (+ copies in
# DEV_JOB_ARTIFACTS). MemAvailable must be >= 10 GiB before each heavy suite, else the run stops.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
P=serving/m0e_20261105_v7; O=$P/tests/out; TREE="$(mktemp -d "$DEV_JOB_SCRATCH/tree.XXXXXX")"
export CUDA_VISIBLE_DEVICES=
S=$O/suite_summary.tsv; : > $S
memok() { local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
          if (( m < 10 )); then echo "STOPPED: MemAvailable ${m} GiB < 10 before $1" | tee -a $S; exit 9; fi; echo "# MemAvailable ${m} GiB before $1" >> $S; }
run() { local name="$1"; shift; local t0=$(date +%s); { echo "# $(date -u) | $*"; "$@"; } > "$O/$name.log" 2>&1; local rc=$?
        printf '%s\t%s\t%ss\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(grep -aE '[0-9]+/[0-9]+ OK|"verdict"|DRYRUN|OK in|MUTATION_TEST|SUMMARY' "$O/$name.log" | tail -1 | tr '\t' ' ' | cut -c1-200)" >> $S; cp "$O/$name.log" "$DEV_JOB_ARTIFACTS/"; }
echo "# start $(date -u)" >> $S
memok stage1
{ echo "# $(date -u) stage 1 on $(md5sum $P/patch.diff) ($(stat -c %s $P/patch.diff) B)"; python3 -I -B serving/tools/check_patch.py --selftest; echo "selftest rc=$?";
  python3 -I -B serving/tools/check_patch.py $P/patch.diff; echo "check_patch rc=$?";
  bash $P/tests/make_tree.sh "$TREE"; echo "make_tree rc=$?"; } > $O/stage1.log 2>&1
printf 'stage1\t%s\t-\t%s\n' "$(grep -c 'rc=0' $O/stage1.log)/3 rc=0" "$(grep -E '^result|^size|^selftest:' $O/stage1.log | tr -s ' ' | tr '\n' ' ')" >> $S; cp $O/stage1.log "$DEV_JOB_ARTIFACTS/"
memok fixtures_cpu;      run fixtures_cpu env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B $P/tests/fixtures_cpu.py --tree "$TREE"
memok prove_device_code; run prove_device_code .venv/bin/python -I -B $P/tests/prove_device_code.py --tree "$TREE"
memok dryrun_probe_cpu;  run dryrun_probe_cpu env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B $P/tests/dryrun_probe_cpu.py --tree "$TREE"
run schema_vs_dryrun python3 -I -B $P/tests/schema_vs_dryrun.py
run test_finalizer .venv/bin/python -I -B $P/tests/test_finalizer.py
run fixtures_scorer python3 -I -B $P/tests/fixtures_scorer.py
run fixtures_stage2b python3 -I -B $P/tests/fixtures_stage2b.py
memok mutation_scorers;  run mutation_scorers python3 -I -B $P/tests/mutation_scorers.py --jobs 8 --out $O/mutation_scorers.json
run test_stage2b_arm python3 -I -B $P/tests/test_stage2b_arm.py
run dryrun_flow python3 -I -B $P/tests/dryrun_flow.py
run test_stop_plan python3 -I -B $P/tests/test_stop_plan.py
memok test_idle_guard;   run test_idle_guard python3 -I -B $P/tests/test_idle_guard.py
run test_operator_paths python3 -I -B $P/tests/test_operator_paths.py
# Kimi's scorer and audit scripts (only the packet path changed; tests/out/kimi_scripts/on_v7/)
K=$O/kimi_scripts/on_v7
for k in adversarial_scorers extra_scorers post_watch_audit price_gate_audit; do
  run "kimi_$k" env DEV_JOB_ARTIFACTS="$K" python3 -I -B "$K/$k.py"; cp "$O/kimi_$k.log" "$K/$k.log"; done
# fail-first on v6's production bytes with v7's final tests (expected outcomes from the rule text and decision A)
F=$O/fail_first
memok fail_first;        run ff_guard_on_v6 env M0E_GUARD_IMPL=v6 python3 -I -B $P/tests/test_idle_guard.py
cp $O/ff_guard_on_v6.log $F/F7_test_idle_guard_on_v6.log
run ff_scorer_on_v6 env M0E_SCORER_PACKET=serving/m0e_20261105_v6 python3 -I -B $P/tests/fixtures_scorer.py
cp $O/ff_scorer_on_v6.log $F/F7_fixtures_scorer_on_v6.log
run ff_stage2b_on_v6 env M0E_SCORER_PACKET=serving/m0e_20261105_v6 python3 -I -B $P/tests/fixtures_stage2b.py
cp $O/ff_stage2b_on_v6.log $F/F7_fixtures_stage2b_on_v6.log
memok ff_mutation;       run ff_mutation_on_v6 env M0E_SCORER_PACKET=serving/m0e_20261105_v6 python3 -I -B $P/tests/mutation_scorers.py --jobs 8 --out $F/F7_mutation_on_v6.json
cp $O/ff_mutation_on_v6.log $F/F7_mutation_on_v6.log
# rehearsal 3's real receipts rescored on copies (v6 vs v7), with the strict schemas on the real records
run rescore_rehearsal3 python3 -I -B $O/rescore_rehearsal3/rescore_r3_v7.py
cp "$DEV_JOB_ARTIFACTS/rescore_r3/rescore.json" $O/rescore_rehearsal3/rescore.json
{ echo "# $(date -u) bash -n"; for f in $(find $P -name '*.sh' ! -path '*/tests/out/*' | sort); do bash -n "$f" && echo "ok $f" || echo "FAIL $f"; done;
  echo "# ast.parse"; python3 -I -B -c "import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('ast.parse ok', len(sys.argv)-1)" $(find $P -name '*.py' ! -path '*/tests/out/*' | sort); } > $O/syntax.log 2>&1
printf 'syntax\t%s\t-\t%s\n' "$(grep -c '^FAIL' $O/syntax.log) bash-n failures" "$(grep -c '^ok ' $O/syntax.log) sh ok; $(grep 'ast.parse ok' $O/syntax.log)" >> $S
R=/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff
{ echo "# $(date -u) $($R --version) check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out"; cd $P && $R check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out . ; echo "ruff rc=$?"; cd - > /dev/null; } > $O/ruff.log 2>&1
printf 'ruff\t%s\t-\t%s\n' "$(grep -o 'ruff rc=[0-9]*' $O/ruff.log)" "$(grep -E 'All checks passed|Found' $O/ruff.log | tail -1)" >> $S
echo "# done $(date -u)" >> $S; cp $S "$DEV_JOB_ARTIFACTS/"
find $P -name __pycache__ -prune -print
