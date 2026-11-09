#!/usr/bin/env bash
# v15 final-bytes suites (the patch stays 8c74d628; Sol's re-check of v14 fixed in the box job), one at a time, CPU only (CUDA_VISIBLE_DEVICES empty). Logs: <v15>/tests/out/<suite>.log (+ copies in
# DEV_JOB_ARTIFACTS). MemAvailable must be >= 10 GiB before each heavy suite, else the run stops.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
P=serving/m0e_20261109_v15; O=$P/tests/out; TREE="$(mktemp -d "$DEV_JOB_SCRATCH/tree.XXXXXX")"; TREE12="$(mktemp -d "$DEV_JOB_SCRATCH/tree12.XXXXXX")"; TREE13="$(mktemp -d "$DEV_JOB_SCRATCH/tree13.XXXXXX")"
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
  bash $P/tests/make_tree.sh "$TREE"; echo "make_tree rc=$?";
  echo "# v14: the pinned test/pytest.ini (manifest) against a55ab7d5's (git show, read only)";
  a=$(git -C serving/sglang show a55ab7d5:test/pytest.ini | md5sum | cut -d' ' -f1); b=$(md5sum < $P/manifest/a55ab7d5_test_pytest.ini | cut -d' ' -f1);
  echo "a55ab7d5 $a manifest $b"; [ "$a" = "$b" ] && [ "$a" = 1bbb1cdb2872e5c27083f565e2a8743e ]; echo "pytest_ini rc=$?"; } > $O/stage1.log 2>&1
printf 'stage1\t%s\t-\t%s\n' "$(grep -c 'rc=0' $O/stage1.log)/4 rc=0" "$(grep -E '^result|^size|^selftest:' $O/stage1.log | tr -s ' ' | tr '\n' ' ')" >> $S; cp $O/stage1.log "$DEV_JOB_ARTIFACTS/"
memok fixtures_cpu;      run fixtures_cpu env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B $P/tests/fixtures_cpu.py --tree "$TREE"
memok prove_device_code; run prove_device_code .venv/bin/python -I -B $P/tests/prove_device_code.py --tree "$TREE" --out $O/device_code_proof.json
# negative control: the same identity proof on v12's two-build tree (6afbe2f6) must say DIFFERENT (exit 1)
bash $P/tests/make_tree.sh "$TREE12" "$PWD/serving/m0e_20261105_v12/patch.diff" > $O/make_tree_v12.log 2>&1
run prove_device_code_on_v12_tree .venv/bin/python -I -B $P/tests/prove_device_code.py --tree "$TREE12" --out $O/device_code_proof_v12_tree.json
# and on v13's one-build tree (1f448599, CUDA 2a541f34): also DIFFERENT (exit 1)
bash $P/tests/make_tree.sh "$TREE13" "$PWD/serving/m0e_20261109_v13/patch.diff" > $O/make_tree_v13.log 2>&1
run prove_device_code_on_v13_tree .venv/bin/python -I -B $P/tests/prove_device_code.py --tree "$TREE13" --out $O/device_code_proof_v13_tree.json
memok dryrun_probe_cpu;  run dryrun_probe_cpu env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B $P/tests/dryrun_probe_cpu.py --tree "$TREE"
run schema_vs_dryrun python3 -I -B $P/tests/schema_vs_dryrun.py
run fixtures_scorer python3 -I -B $P/tests/fixtures_scorer.py
run fixtures_stage2b python3 -I -B $P/tests/fixtures_stage2b.py
memok mutation_scorers;  run mutation_scorers python3 -I -B $P/tests/mutation_scorers.py --jobs 8 --out $O/mutation_scorers.json
run test_stage2b_arm python3 -I -B $P/tests/test_stage2b_arm.py
run dryrun_flow python3 -I -B $P/tests/dryrun_flow.py
run test_stop_plan python3 -I -B $P/tests/test_stop_plan.py
memok test_idle_guard;   run test_idle_guard python3 -I -B $P/tests/test_idle_guard.py
run test_operator_paths python3 -I -B $P/tests/test_operator_paths.py
# v14/v15 REPORT ONLY: the companion step (report_only.sh / companion.py / companion_tree.sh with a stub docker and pytest)
memok test_companion;    run test_companion env CUDA_VISIBLE_DEVICES= python3 -I -B $P/tests/test_companion.py
run companion_sync_perms python3 -I -B $O/companion_sync_perms.py
# v15: Sol's two findings as fixtures (decode faults through the producer chain; the reserve with a file clock and the real
# cleanup); on this packet all pass; the fail-first run on v14 must fail D1-D3 and R1
memok test_report_only_isolation; run test_report_only_isolation env CUDA_VISIBLE_DEVICES= python3 -I -B $P/tests/test_report_only_isolation.py
run ff_isolation_on_v14 env CUDA_VISIBLE_DEVICES= python3 -I -B $P/tests/test_report_only_isolation.py --packet serving/m0e_20261109_v14
# Kimi's scripts (the packet path changed; adversarial_scorers' one small-build case uses the 32-row calls, t32; tests/out/kimi_scripts/on_v15/)
K=$O/kimi_scripts/on_v15
for k in adversarial_scorers extra_scorers post_watch_audit price_gate_audit; do
  run "kimi_$k" env DEV_JOB_ARTIFACTS="$K" python3 -I -B "$K/$k.py"; cp "$O/kimi_$k.log" "$K/$k.log"; done
# v15 fail-first where the scorer logic changed: v15's scorer fixtures on v14's scorer (the decode rows in Part B's records,
# stripped) and on v13's; both must fail cases
F=$O/fail_first
for v in v14 v13; do
  run "ff_fixtures_scorer_on_$v" env M0E_SCORER_PACKET=serving/m0e_20261109_$v python3 -I -B $P/tests/fixtures_scorer.py
  cp $O/ff_fixtures_scorer_on_$v.log $F/F15_fixtures_scorer_on_$v.log
done
# v15 REPORT ONLY fail-first: a broken scorer that reads the decode step's exit code into the verdict, built in scratch
MUT="$(mktemp -d "$DEV_JOB_SCRATCH/mutants.XXXXXX")"; python3 -I -B $F/make_mutants.py "$MUT" > $F/make_mutants.log 2>&1
run ff_fixtures_scorer_F15a_decode_in_verdict env M0E_SCORER_PACKET="$MUT/F15a_decode_in_verdict" python3 -I -B $P/tests/fixtures_scorer.py
cp $O/ff_fixtures_scorer_F15a_decode_in_verdict.log $F/
memok ff_mutation_F15a;  run ff_mutation_F15a_decode_in_verdict env M0E_SCORER_PACKET="$MUT/F15a_decode_in_verdict" python3 -I -B $P/tests/mutation_scorers.py --jobs 8 --out $F/ff_mutation_F15a.json
cp $O/ff_mutation_F15a_decode_in_verdict.log $F/
run s6_negative_control python3 -I -B -c "
import importlib.util, io, os, contextlib
out = {}
for impl in ('v9', 'v8'):
    os.environ['M0E_GUARD_IMPL'] = impl
    spec = importlib.util.spec_from_file_location('t_' + impl, '$P/tests/test_idle_guard.py'); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            t.c11_sources(); out[impl] = [ln[:7] for ln in buf.getvalue().splitlines() if ln[5:7] in ('S5', 'S6')]
        except Exception as e:
            out[impl] = ['raised ' + type(e).__name__]
    print(impl, out[impl])
ok = all(r != ['OK   S5', 'OK   S6'] for r in out.values())
print(f'S6_NEGATIVE_CONTROL {2 if ok else 0}/2 OK (S5/S6 do not pass on v9 or v8)')
raise SystemExit(0 if ok else 1)
"
# fail-first for the seal's comment-only checks (flow.sh, run_m0e.sh, test_idle_guard.py): real files pass, mutants caught
run seal_comment_only_nc python3 -I -B $O/seal_negative_control/seal_comment_only_nc.py
# rehearsal 3's real receipts rescored on a copy with v15's stage 2b scorer (v12's but PATCH_MD5), against v12's recorded rescore
run rescore_rehearsal3 python3 -I -B $O/rescore_rehearsal3/rescore_r3_v15.py
{ echo "# $(date -u) bash -n"; for f in $(find $P -name '*.sh' ! -path '*/tests/out/*' | sort); do bash -n "$f" && echo "ok $f" || echo "FAIL $f"; done;
  echo "# ast.parse"; python3 -I -B -c "import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('ast.parse ok', len(sys.argv)-1)" $(find $P -name '*.py' ! -path '*/tests/out/*' | sort); } > $O/syntax.log 2>&1
printf 'syntax\t%s\t-\t%s\n' "$(grep -c '^FAIL' $O/syntax.log) bash-n failures" "$(grep -c '^ok ' $O/syntax.log) sh ok; $(grep 'ast.parse ok' $O/syntax.log)" >> $S
R=/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff
{ echo "# $(date -u) $($R --version) check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out"; cd $P && $R check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out . ; echo "ruff rc=$?"; cd - > /dev/null; } > $O/ruff.log 2>&1
printf 'ruff\t%s\t-\t%s\n' "$(grep -o 'ruff rc=[0-9]*' $O/ruff.log)" "$(grep -E 'All checks passed|Found' $O/ruff.log | tail -1)" >> $S
echo "# done $(date -u)" >> $S; cp $S "$DEV_JOB_ARTIFACTS/"
echo "# pycache or pyc in the packet after the run: $(find $P -name __pycache__ -o -name '*.pyc' | wc -l)" >> $S; cp $S "$DEV_JOB_ARTIFACTS/"
# the operator-prep lesson (SESSION_DIFF.md): every synced file o+r, every directory o+rx (dev-job writes 600 / 700)
chmod -R o+rX $P; echo "# files without o+r after chmod: $(find $P ! -perm -o+r | wc -l)" >> $S; cp $S "$DEV_JOB_ARTIFACTS/"
