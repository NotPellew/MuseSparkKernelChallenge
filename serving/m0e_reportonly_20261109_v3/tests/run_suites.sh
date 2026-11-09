#!/usr/bin/env bash
# Every suite of the report-only packet, CPU only, on its final bytes (PREREG.md; REPORT.md section 2). Run from the repo root
# inside a dev-job session:  dev-job run --job "$job" -- bash serving/m0e_reportonly_20261109_v3/tests/run_suites.sh
# Heavy suites wait (own clock, at most 30 min) until MemAvailable >= 10 GiB. Logs and suite_summary.tsv in tests/out/.
set -uo pipefail
umask 022
P=serving/m0e_reportonly_20261109_v3
O=$P/tests/out
PY=.venv/bin/python
R=/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff
mkdir -p "$O"
S=$O/suite_summary.tsv
printf 'suite\trc\tseconds\tresult\n' > "$S"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
mem_gate() {  # wait for MemAvailable >= 10 GiB (the rule), on our own clock
  local t0 kb
  t0=$(date +%s)
  while :; do
    kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    (( kb >= 10 * 1024 * 1024 )) && { echo "$(date -u +%H:%M:%S) MemAvailable $((kb / 1024 / 1024)) GiB" >> "$O/mem_gate.log"; return 0; }
    (( $(date +%s) - t0 > 1800 )) && { echo "$(date -u +%H:%M:%S) MemAvailable stayed below 10 GiB for 30 min" >> "$O/mem_gate.log"; return 1; }
    sleep 30
  done
}
snapshot() { (cd "$P" && find . -type f -not -path './tests/out/*' -not -path './desk/out/*' -print0 | LC_ALL=C sort -z | xargs -0 md5sum); }
run() {  # NAME HEAVY CMD...: one suite, its log, its last line in the summary
  local name="$1" heavy="$2" t0 rc
  shift 2
  if ((heavy)); then mem_gate || { printf '%s\tSKIPPED\t-\tMemAvailable < 10 GiB\n' "$name" >> "$S"; return; }; fi
  t0=$(date +%s)
  { echo "# $(date -u) $*"; "$@"; } > "$O/$name.log" 2>&1
  rc=$?
  printf '%s\t%s\t%s\t%s\n' "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(grep -E '^[A-Z0-9_]+ [0-9]+/[0-9]+ |^DRYRUN|^\| t|^SOL_REPROS|^SOL_V2_REPROS|^INVENTORY' "$O/$name.log" | tail -1 | cut -c1-200)" >> "$S"
}
date -u > "$O/run_started_utc.txt"
snapshot > "$O/packet_before.md5"
(cd serving/m0e_reportonly_20261109 && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/first_packet_before.md5"
(cd serving/m0e_reportonly_20261109_v2 && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/v2_packet_before.md5"
(cd h200/results/m0e_20261109T130658Z && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/main_results_before.md5"
# syntax and lint
{ for f in $(find $P -name '*.sh' -not -path "*/tests/out/*"); do bash -n "$f" && echo "ok $f" || echo "FAIL $f"; done
  for f in $(find $P -name '*.py' -not -path "*/tests/out/*"); do $PY -I -B -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" && echo "ok $f" || echo "FAIL $f"; done; } > "$O/syntax.log" 2>&1
printf 'syntax\t%s\t-\t%s sh+py parse, %s fail\n' "$(grep -c '^FAIL' "$O/syntax.log")" "$(grep -c '^ok' "$O/syntax.log")" "$(grep -c '^FAIL' "$O/syntax.log")" >> "$S"
{ echo "# $(date -u) $($R --version) check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out"; (cd $P && $R check --isolated --no-cache --select=F401,F821,F823,UP037 --exclude tests/out .); echo "ruff rc=$?"; } > "$O/ruff.log" 2>&1
printf 'ruff\t%s\t-\t%s\n' "$(grep -o 'ruff rc=[0-9]*' "$O/ruff.log")" "$(grep -E 'All checks passed|Found' "$O/ruff.log" | tail -1)" >> "$S"
run test_stop_plan_ro 0 $PY -I -B $P/tests/test_stop_plan_ro.py
run test_operator_ro 0 $PY -I -B $P/tests/test_operator_ro.py
run test_idle_guard 0 $PY -I -B $P/tests/test_idle_guard.py
run test_ro_lib 1 $PY -I -B $P/tests/test_ro_lib.py
run test_summary 1 $PY -I -B $P/tests/test_summary.py
run test_deadlines 1 $PY -I -B $P/tests/test_deadlines.py
run dryrun_ro_probe_cpu 1 $PY -I -B $P/tests/dryrun_ro_probe_cpu.py
run desk_margins 0 $PY -I -B $P/desk/margins.py
run inventory 0 $PY -I -B $P/tools/make_inventory.py --check
# v2 fail-first (Sol's re-check of the first packet): his four reproductions MUST FAIL on the first packet's code and hold on
# v2's; then the mutants of blockers 2-4 (blocker 1's are in test_ro_lib)
run sol_v1_repros_on_v1 1 $PY -I -B $P/tests/fail_first_v2.py --packet serving/m0e_reportonly_20261109
run sol_v1_repros_on_v3 1 $PY -I -B $P/tests/fail_first_v2.py --packet serving/m0e_reportonly_20261109_v3
run fail_first_v2_mutants 1 $PY -I -B $P/tests/fail_first_v2.py --mutants
# v3 fail-first (Sol's re-check of v2): his v2 reproductions MUST FAIL on v2's code and hold on v3's; then the v3 class mutants
run sol_v2_repros_on_v2 1 $PY -I -B $P/tests/fail_first_v3.py --packet serving/m0e_reportonly_20261109_v2
run sol_v2_repros_on_v3 1 $PY -I -B $P/tests/fail_first_v3.py --packet serving/m0e_reportonly_20261109_v3
run fail_first_v3_mutants 1 $PY -I -B $P/tests/fail_first_v3.py --mutants
# fail-first for the summary: two deliberately broken copies must FAIL the fixtures (and the real bytes pass them, above)
ff() {  # NAME PYEDIT: a broken copy of ro_summary.py in TMPDIR, with the manifest beside it; the fixtures must fail
  local name="$1" edit="$2" d
  d="$(mktemp -d)"; mkdir -p "$d/box" "$d/manifest"; cp $P/box/ro_summary.py "$d/box/"; cp $P/manifest/items.json $P/manifest/companion_inventory.json "$d/manifest/"
  $PY -I -B -c "import sys,pathlib; p=pathlib.Path(sys.argv[1]); s=p.read_text(); a,b=sys.argv[2].split('|||'); assert s.count(a)==1, 'pattern'; p.write_text(s.replace(a,b))" "$d/box/ro_summary.py" "$edit"
  RO_SUMMARY="$d/box/ro_summary.py" RO_SUMMARY_FIXTURES_ONLY=1 $PY -I -B $P/tests/test_summary.py > "$O/ff_summary_$name.log" 2>&1
  local rc=$?
  printf 'ff_summary_%s\t%s\t-\t%s (must be nonzero with named failing fixtures, no traceback: %s fail: %s; tracebacks %s)\n' "$name" "$rc" \
    "$(tail -1 "$O/ff_summary_$name.log")" "$(grep -c '^FAIL' "$O/ff_summary_$name.log")" \
    "$(grep '^FAIL' "$O/ff_summary_$name.log" | cut -c6-9 | tr -d ' ' | tr '\n' ',')" "$(grep -c '^Traceback' "$O/ff_summary_$name.log")" >> "$S"
  rm -rf "$d"
}
ff cleanup_flag_only '    out = {"verified": read(res / "cleanup_verified.txt") == "1" and receipt_ok and finals_ok and hosts_ok,|||    out = {"verified": read(res / "cleanup_verified.txt") == "1",'
ff lax_item_schema 'def item_problems(tag: str, it: dict, rec) -> list:
    if not isinstance(rec, dict):|||def item_problems(tag: str, it: dict, rec) -> list:
    return [] if isinstance(rec, dict) and isinstance(rec.get("decode_rows"), dict) and set(rec["decode_rows"]) == set(WIDTHS) else ["record missing or not a JSON object"]
    if not isinstance(rec, dict):'
(cd h200/results/m0e_20261109T130658Z && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/main_results_after.md5"
cmp -s "$O/main_results_before.md5" "$O/main_results_after.md5" && r=unchanged || r=CHANGED
printf 'main_results_md5s\t%s\t-\t%s files %s\n' "$([[ $r == unchanged ]] && echo 0 || echo 1)" "$(wc -l < "$O/main_results_after.md5")" "$r" >> "$S"
(cd serving/m0e_reportonly_20261109 && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/first_packet_after.md5"
cmp -s "$O/first_packet_before.md5" "$O/first_packet_after.md5" && (cd serving/m0e_reportonly_20261109 && md5sum -c --quiet MD5SUMS) && r=unchanged || r=CHANGED
printf 'first_packet_md5s\t%s\t-\t%s files %s, its MD5SUMS verifies\n' "$([[ $r == unchanged ]] && echo 0 || echo 1)" "$(wc -l < "$O/first_packet_after.md5")" "$r" >> "$S"
(cd serving/m0e_reportonly_20261109_v2 && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 md5sum) > "$O/v2_packet_after.md5"
cmp -s "$O/v2_packet_before.md5" "$O/v2_packet_after.md5" && (cd serving/m0e_reportonly_20261109_v2 && md5sum -c --quiet MD5SUMS) && r=unchanged || r=CHANGED
printf 'v2_packet_md5s\t%s\t-\t%s files %s, its MD5SUMS verifies\n' "$([[ $r == unchanged ]] && echo 0 || echo 1)" "$(wc -l < "$O/v2_packet_after.md5")" "$r" >> "$S"
snapshot > "$O/packet_after.md5"
cmp -s "$O/packet_before.md5" "$O/packet_after.md5" && r=unchanged || r=CHANGED
printf 'packet_md5s\t%s\t-\t%s files %s\n' "$([[ $r == unchanged ]] && echo 0 || echo 1)" "$(wc -l < "$O/packet_after.md5")" "$r" >> "$S"
chmod -R o+rX "$O" "$P/desk/out"
pyc=$(find $P -name __pycache__ | wc -l)
nor=$(find $P \( -type f ! -perm -o+r \) -o \( -type d ! -perm -o+rx \) | wc -l)
printf 'hygiene\t%s\t-\t%s __pycache__, %s without o+r / o+rx\n' "$(( pyc + nor ))" "$pyc" "$nor" >> "$S"
date -u > "$O/run_ended_utc.txt"
column -t -s $'\t' "$S"
