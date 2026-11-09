#!/usr/bin/env bash
# Companion packet: every suite on the final bytes, one at a time, CPU only (CUDA_VISIBLE_DEVICES empty), inside dev-job:
#   dev-job run --job "$job" -- bash serving/m0e_companion_20261109_v3/tests/run_suites.sh
# Logs: <packet>/tests/out/<suite>.log (+ copies in DEV_JOB_ARTIFACTS); summary tests/out/suite_summary.tsv. MemAvailable
# must be >= 10 GiB before each heavy suite, else the run stops. Writes only tests/out/ and dev-job scratch.
set -u
umask 022   # evidence o+r, directories o+rx (dev-job's own umask is 077)
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
P=serving/m0e_companion_20261109_v3; O=$P/tests/out; mkdir -p "$O"
TREE="$(mktemp -d "$DEV_JOB_SCRATCH/tree.XXXXXX")"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
S=$O/suite_summary.tsv; : > "$S"
memok() { local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
          if (( m < 10 )); then echo "STOPPED: MemAvailable ${m} GiB < 10 before $1" | tee -a "$S"; exit 9; fi
          echo "# MemAvailable ${m} GiB, disk $(df -BG --output=avail "$DEV_JOB_SCRATCH" | tail -1 | tr -d ' ') free, before $1" >> "$S"; }
run() { local name="$1"; shift; local t0; t0=$(date +%s); { echo "# $(date -u) | $*"; "$@"; echo "rc=$?"; } > "$O/$name.log" 2>&1
        printf '%s\t%s\t%ss\t%s\n' "$name" "$(grep -o '^rc=[0-9]*' "$O/$name.log" | tail -1)" "$(( $(date +%s) - t0 ))" \
          "$(grep -aE '[0-9]+/[0-9]+ OK|PREP1|SEAL|All checks passed|Found [0-9]+ error|ast.parse ok' "$O/$name.log" | tail -1 | tr '\t' ' ' | cut -c1-200)" >> "$S"
        cp "$O/$name.log" "$DEV_JOB_ARTIFACTS/"; }
integrity() {  # the packets this one must never touch, and the main job's results
  local d f
  for d in serving/m0e_20261109_v16:MD5SUMS_m0e serving/m0e_reportonly_20261109:MD5SUMS serving/m0e_reportonly_20261109_v2:MD5SUMS \
           serving/m0e_reportonly_20261109_v3:MD5SUMS serving/m0e_reshape_20261109_v4_companion:MD5SUMS \
           serving/m0e_companion_20261109:MD5SUMS_m0e serving/m0e_companion_20261109_v2:MD5SUMS_m0e; do
    f="${d#*:}"; d="${d%%:*}"; (cd "$d" && md5sum -c --quiet "$f") && echo "ok $d/$f" || echo "FAIL $d/$f"
  done
  find h200/results/m0e_20261109T130658Z h200/results/m0e_ops_20261109T130658Z -type f -print0 | sort -z | xargs -0 md5sum | md5sum | sed 's/^/v16 run records: /'
}
echo "# start $(date -u)" >> "$S"
integrity > "$O/integrity_before.log" 2>&1
# ---- stage-1 style checks of the patch bytes (unchanged from v16: the same md5) and the syntax of every file
{ echo "# $(date -u) $(md5sum $P/patch.diff)"; python3 -I -B serving/tools/check_patch.py --selftest; echo "selftest rc=$?"
  python3 -I -B serving/tools/check_patch.py $P/patch.diff; echo "check_patch rc=$?"
  bash $P/tests/make_tree.sh "$TREE"; echo "make_tree rc=$?"; } > "$O/stage1.log" 2>&1
printf 'stage1\t%s\t-\t%s\n' "$(grep -c 'rc=0' "$O/stage1.log")/3 rc=0" "$(grep -E '^result|^selftest:' "$O/stage1.log" | tr -s ' ' | tr '\n' ' ' | cut -c1-160)" >> "$S"
{ for f in $(find $P -name '*.sh' ! -path '*/tests/out/*' | sort); do bash -n "$f" && echo "ok $f" || echo "FAIL $f"; done
  python3 -I -B -c "import ast,sys; [ast.parse(open(f).read(), f) for f in sys.argv[1:]]; print('ast.parse ok', len(sys.argv)-1)" \
    $(find $P -name '*.py' ! -path '*/tests/out/*' | sort); echo "rc=$?"; } > "$O/syntax.log" 2>&1
printf 'syntax\t%s\t-\t%s\n' "$(grep -c '^FAIL' "$O/syntax.log") bash-n failures" "$(grep -c '^ok ' "$O/syntax.log") sh ok; $(grep 'ast.parse ok' "$O/syntax.log")" >> "$S"
R=/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff
run ruff bash -c "cd $P && $R --version && $R check --isolated --no-cache --select=F401,F821,F823,UP037,E9 --exclude tests/out ."
# ---- the suites
run dryrun_flow python3 -I -B $P/tests/dryrun_flow.py
run test_stop_plan python3 -I -B $P/tests/test_stop_plan.py
run test_operator_paths python3 -I -B $P/tests/test_operator_paths.py
memok test_idle_guard;      run test_idle_guard python3 -I -B $P/tests/test_idle_guard.py
memok test_operator_procs;  run test_operator_procs python3 -I -B $P/tests/test_operator_procs.py --json $O/operator_procs.json
memok test_desk_companion;  run test_desk_companion python3 -I -B $P/tests/test_desk_companion.py --json $O/desk_companion_tests.json
memok dryrun_launcher;      run dryrun_launcher python3 -I -B $P/tests/dryrun_launcher.py --json $O/dryrun_launcher.json
run prep1_permissions python3 -I -B $P/tests/check_prep_permissions.py --json $O/prep1_permissions.json
run test_seal_rules python3 -I -B $P/tests/test_seal_rules.py
# ---- the seal rules, checked before sealing (no write: the proofs only; --check is for after the seal)
run seal_rules python3 -I -B -c "
import importlib.util, sys
spec = importlib.util.spec_from_file_location('s', '$P/tools/seal_companion.py'); s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
s.check_seals(); s.classify(); d = {}; s.prove_run(d); s.prove_stop_plan(d); s.prove_session(d); s.prove_docs_and_tests(d); s.prove_v2({})
print('SEAL RULES', len(d), 'changed files proven, 1/1 OK')"
integrity > "$O/integrity_after.log" 2>&1
if cmp -s "$O/integrity_before.log" "$O/integrity_after.log" && ! grep -q '^FAIL' "$O/integrity_after.log"; then r=0; else r=1; fi
printf 'integrity\trc=%s\t-\t%s\n' "$r" "$(grep -c '^ok ' "$O/integrity_after.log") packets verify, unchanged across the run; v16 run records unchanged" >> "$S"
{ echo "__pycache__: $(find $P -name __pycache__ | wc -l)"; echo "not o+r: $(find $P -type f ! -perm -o+r | wc -l)"
  echo "dirs not o+rx: $(find $P -type d ! -perm -o+rx | wc -l)"; } > "$O/hygiene.log"
printf 'hygiene\t-\t-\t%s\n' "$(tr '\n' ' ' < "$O/hygiene.log")" >> "$S"
rm -rf "$TREE"
echo "# end $(date -u)" >> "$S"
cp "$S" "$DEV_JOB_ARTIFACTS/"
cat "$S"
