#!/usr/bin/env bash
# Every offline proof of the ev1 job in one command, in order, run FROM A PRIVATE COPY (tools/make_mirror.sh), so the
# packet's files are never written; the copy's root stands for the repo. No VM, no okc, no network; the judge image f832b5c3
# must be present locally; SGL_REPO must hold commit 297e54fd. Two suites use this PC's GPU through dev/gpurun (the shared
# GPU lock, memory caps): mem_dryrun_local and launcher_parts_local (sm_120: the WGS cases skip; plumbing, not numbers).
#   bash <copy>/serving/m0e_20261112_ev3/tools/make_mirror.sh <copy>      (from the real repo)
#   SGL_REPO=<git repo with 297e54fd> bash <copy>/serving/m0e_20261112_ev3/tools/run_tests_ev1.sh <empty work dir> <empty log dir>
# A suite passes only if its command exits 0 AND its log has its pass line; a fail-first control (ff_*) only if its command
# exits NONZERO AND its log has the refusal it must show. Exit 0 only if every suite and control passed; SUMMARY.txt in the
# log dir has one line per suite, and its last line the count.
set -uo pipefail
WORK="$1"; LOG="$2"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="serving/m0e_20261112_ev3"; V3="serving/m0e_companion_20261109_v3"
RUFF="${RUFF:-/home/yannic/Documents/Repos/EmailMan/.venv/bin/ruff}"
IMG=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
BASE=297e54fd105e974cdf401e5b4d20253a22c16f90
cd "$REPO"
[[ ! -e .git ]] || { echo "refusing: run from a private copy (tools/make_mirror.sh), not the repo" >&2; exit 2; }
mkdir -p "$WORK" "$LOG"
[[ -z "$(ls -A "$WORK")" && -z "$(ls -A "$LOG")" ]] || { echo "want an empty work dir and an empty log dir" >&2; exit 2; }
: "${SGL_REPO:?set SGL_REPO to a git repo that has commit $BASE}"
date -u > "$LOG/started_utc.txt"
{ python3 -c 'import sys; print("python3", sys.version.split()[0])'; "$RUFF" --version; docker --version
  docker image inspect --format '{{.Id}}' "$IMG"; } > "$LOG/env.txt" 2>&1
FAILED=0
N=0
memok() { local m; m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable ${m} GiB before $1" >> "$LOG/memory.txt"
          (( m >= 10 )) || { echo "STOPPED: MemAvailable ${m} GiB < 10 before $1" | tee -a "$LOG/SUMMARY.txt"; exit 9; }; }
record() { N=$((N + 1)); echo "$1" | tee -a "$LOG/SUMMARY.txt"; }
marker() { python3 -I -c 'import re, sys; sys.exit(0 if re.search(sys.argv[1], open(sys.argv[2], errors="replace").read(), re.M) else 1)' "$1" "$2"; }
suite() {  # NAME PASS_REGEX CMD...
  local name="$1" pass="$2" rc m
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if marker "$pass" "$LOG/$name.log"; then m=yes; else m=no; fi
  if [[ $rc == 0 && $m == yes ]]; then record "$name rc=$rc pass_line=$m PASS"; else record "$name rc=$rc pass_line=$m FAIL"; FAILED=1; fi
}
control() {  # NAME REFUSAL_REGEX CMD...: rc nonzero and the refusal line
  local name="$1" pass="$2" rc m
  shift 2
  "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  if marker "$pass" "$LOG/$name.log"; then m=yes; else m=no; fi
  if [[ $rc != 0 && $m == yes ]]; then record "$name rc=$rc refusal_line=$m PASS (refused, as required)"
  else record "$name rc=$rc refusal_line=$m FAIL (not refused as required)"; FAILED=1; fi
}
NEWPY=(box/ev1_mem.py box/ev1_companion.py box/ev1_mem_score.py box/ev1_summary.py tools/make_plan_ev1.py tools/seal_ev1.py
       tests/fixtures_companion.py tests/mutation_companion.py tests/fixtures_mem_score.py tests/dryrun_flow_ev1.py
       tests/mem_dryrun_local.py tests/launcher_parts_local.py tests/seal_nc_ev1.py tests/mutation_mem_score.py tests/test_meter.py)

# ---- the seal and the packet's own claims
suite seal_check '^CHECKED .*PREREG [0-9a-f]{32}' python3 -I -B "$P/tools/seal_ev1.py" --check
suite plan_regenerates '^fetch_plan_ev1.json matches the generator$' python3 -I -B "$P/tools/make_plan_ev1.py" --check
suite syntax '^SYNTAX_OK$' bash -c "cd '$P' && for f in box/*.sh box/operator/*.sh tools/*.sh tests/*.sh; do bash -n \"\$f\" || exit 1; done && python3 -m py_compile ${NEWPY[*]} box/operator/session.py box/operator/stop_plan.py tests/test_*.py && echo SYNTAX_OK"
suite ruff_pyflakes '^All checks passed!$' bash -c "cd '$P' && '$RUFF' check --no-cache --select F,E9 --line-length 140 ${NEWPY[*]}"
# ---- the trees: patched (v2c), stock (297e54fd), NC; each refused by the other's md5 list
T="$WORK/tree"; mkdir "$T"; TB="$WORK/base"; mkdir "$TB"; TN="$WORK/nc"
suite make_tree '^TREE_MD5_OK 14$' bash -c "SGL_REPO='$SGL_REPO' bash '$P/tests/make_tree.sh' '$T' '$P/patch.diff' && cd '$T' && md5sum -c --quiet '$REPO/$P/manifest/tree_m0e.md5' && echo TREE_MD5_OK \$(wc -l < '$REPO/$P/manifest/tree_m0e.md5')"
suite base_tree '^BASE_MD5_OK 6056$' bash -c "git -C '$SGL_REPO' archive $BASE python/sglang | tar -x -C '$TB' && cd '$TB' && md5sum -c --quiet '$REPO/$P/manifest/base_297e54fd.md5' && echo BASE_MD5_OK \$(wc -l < '$REPO/$P/manifest/base_297e54fd.md5')"
suite nc_tree '^NC_TREE_MD5_OK 14$' bash -c "cp -a '$T' '$TN' && cd '$TN' && git apply --whitespace=error-all '$REPO/$P/manifest/nc_mutation.diff' && md5sum -c --quiet '$REPO/$P/manifest/nc_tree.md5' && echo NC_TREE_MD5_OK \$(wc -l < '$REPO/$P/manifest/nc_tree.md5')"
control ff_nc_md5_refuses_clean_tree 'wgs_common.cuh: FAILED' bash -c "cd '$T' && md5sum -c '$REPO/$P/manifest/nc_tree.md5'"
control ff_tree_md5_refuses_nc_tree 'wgs_common.cuh: FAILED' bash -c "cd '$TN' && md5sum -c '$REPO/$P/manifest/tree_m0e.md5'"
# ---- the companion in the judge image (CPU): inventories, the CPU run, the two fail-first versions of the quantization file
# The companion trees are laid out as the box's (box/run_ev1.sh section 2a): python/ (the tree's package) and the packet's
# companion/test as test/, nothing else (make_tree.sh's trees are whole repo archives with their own test/).
CT="$WORK/ctree"; CN="$WORK/cnc"; mkdir "$CT" "$CN"
cp -a "$T/python" "$CT/"; cp -a "$TN/python" "$CN/"
for t in "$CT" "$CN"; do cp -r "$P/companion/test" "$t/test"; (cd "$t" && md5sum -c --quiet "$REPO/$P/manifest/companion_tests.md5") || echo "COMPANION_TREE_MD5_FAILED $t" >> "$LOG/SUMMARY.txt"; done
chmod -R a+rX "$WORK"
suite inventory '^INVENTORY_EQUAL 141 72 47$' bash -c "bash '$P/tools/collect_inventory.sh' '$CT' '$WORK/inv' && for r in gpu cpu nc; do cmp \"$WORK/inv/companion_\${r}_cases.txt\" \"$P/manifest/companion_\${r}_cases.txt\" || exit 1; done && echo INVENTORY_EQUAL \$(wc -l < '$P/manifest/companion_gpu_cases.txt') \$(wc -l < '$P/manifest/companion_cpu_cases.txt') \$(wc -l < '$P/manifest/companion_nc_cases.txt')"
cpu_run() {  # TREE OUT: the box's CPU companion command (box/companion_args.sh), in the image, CPU only; prints the JUnit totals
  local tree="$1" out="$2"
  mkdir -p "$out"; chmod 777 "$out"
  # shellcheck source=../box/companion_args.sh
  source "$P/box/companion_args.sh"
  timeout -s KILL 600 docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH="$tree/python" \
    -e CUDA_VISIBLE_DEVICES= -e PYTHONDONTWRITEBYTECODE=1 -v "$tree:$tree:ro" -v "$out:$out" -w "$tree" "$IMG" \
    python3 -m pytest -v -p no:cacheprovider --junitxml="$out/cpu_companion.xml" "${COMP_CPU_ARGS[@]}" > "$out/cpu.log" 2>&1
  local rc=$?
  echo "pytest rc=$rc"
  grep -o '<testsuite name="pytest" errors="[0-9]*" failures="[0-9]*" skipped="[0-9]*" tests="[0-9]*"' "$out/cpu_companion.xml" 2>/dev/null || echo "no junit"
  tail -1 "$out/cpu.log"
  return $rc
}
suite cpu_companion_v2c '^<testsuite name="pytest" errors="0" failures="0" skipped="0" tests="72"$' cpu_run "$CT" "$WORK/cpu_ported"
Q=test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py
TI="$WORK/tree_importonly"; TO="$WORK/tree_original"
cp -a "$CT" "$TI"; cp -a "$CT" "$TO"
python3 -I - "$TI/$Q" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1]); lines = p.read_text().splitlines(keepends=True)
k = next(i for i, ln in enumerate(lines) if ln.startswith("        # The model configuration the hook's online-update policy"))
p.write_text("".join(lines[:k] + lines[k + 6:]))   # the import port only (the 6 fixture lines removed)
PY
cp "serving/m0e_reshape_20261109_v4_companion/$Q" "$TO/$Q"   # the reshape packet's file: neither port
control ff_cpu_companion_import_port_only 'errors="0" failures="6" skipped="0" tests="72"' cpu_run "$TI" "$WORK/cpu_importonly"
control ff_cpu_companion_unported 'ModuleNotFoundError|ImportError|error' cpu_run "$TO" "$WORK/cpu_original"
# ---- both CUDA sources compile for sm_90a (nvcc 13.0 in the image, CPU only)
memok compile_clean
suite compile_clean '^COMPILE_CHECK_OK b3a158cece92cfef ' bash "$P/tools/compile_check.sh" "$T" "$WORK/cc_clean"
memok compile_nc
suite compile_nc '^COMPILE_CHECK_OK c7966bbe12800382 ' bash "$P/tools/compile_check.sh" "$TN" "$WORK/cc_nc"
# ---- the verdict parsers and the flow
suite fixtures_companion '^EV1_COMPANION_FIXTURES 27/27 OK$' python3 -I -B "$P/tests/fixtures_companion.py"
suite mutation_companion '^EV1_COMPANION_MUTATION OK: [0-9]+ mutants, 0 unwhitelisted PASS/CAUGHT, 0 crashes$' python3 -I -B "$P/tests/mutation_companion.py"
suite fixtures_mem_score '^EV1_MEM_SCORE_FIXTURES 41/41 OK$' python3 -I -B "$P/tests/fixtures_mem_score.py"
# ev2 (Sol's ev1 QA B1): every required record dropped or contradicted reads INCOMPLETE; the fail-first runs Sol's record
# cases (his review_probes.py) through ev1's own fixtures and scorer, which must leak them
suite mutation_mem_score '^EV2_MEM_SCORE_MUTATION OK: [0-9]+ mutants, [0-9]+ INCOMPLETE, 0 COMPLETE outside the whitelist, 0 neutral broken, 0 crashes$' python3 -I -B "$P/tests/mutation_mem_score.py"
control ff_ev1_scorer_leaks_sol_cases '^EV1_SCORER_LEAKS 7 of 7$' python3 -I -B "$P/tests/mutation_mem_score.py" --ff-ev1 serving/m0e_20261112_ev1
# ev3 (Sol's ev2 re-check B1): the cross-record mutants (P1 P2 P2e P3 P4, both arms, Sol's flip) must ALL leak on ev2's scorer
control ff_ev2_scorer_leaks_cross_cases '^EV2_SCORER_CROSS_LEAKS 28 of 28$' python3 -I -B "$P/tests/mutation_mem_score.py" --ff-ev2 serving/m0e_20261112_ev2
# ev2 (B2): the real sampler code on a modelled provider
suite test_meter '^EV2_METER_TESTS 4/4 OK$' python3 -I -B "$P/tests/test_meter.py"
suite dryrun_flow_ev1 '^EV1_FLOW_DRYRUN 6/6 OK$' python3 -I -B "$P/tests/dryrun_flow_ev1.py"
FFL="$WORK/ff_flow"; mkdir -p "$FFL/box" "$FFL/tests"; cp "$P/tests/dryrun_flow_ev1.py" "$FFL/tests/"
sed 's/comp_run "$n" || true; done.*/comp_run "$n"; done/' "$P/box/flow.sh" > "$FFL/box/flow.sh"
control ff_flow_without_or_true '^FAIL D3 ' python3 -I -B "$FFL/tests/dryrun_flow_ev1.py"
# ---- v23's process-control suites on ev1's launcher and operator files
suite test_stop_plan '^M0E_STOP_PLAN_TESTS 29/29 OK$' python3 -I -B "$P/tests/test_stop_plan.py"
FFS="$WORK/ff_stop"; mkdir -p "$FFS/box/operator" "$FFS/tests"; cp -r "$P/box" "$FFS/"; cp "$P/tests/test_stop_plan.py" "$FFS/tests/"
cp serving/m0e_20261111_v23/box/operator/stop_plan.py "$FFS/box/operator/stop_plan.py"
control ff_stop_plan_v23_window_over_cap '^FAIL E2 .*\[86\.17\]' python3 -I -B "$FFS/tests/test_stop_plan.py"
suite test_operator_paths '^M0E_OPERATOR_PATHS_TESTS 35/35 OK$' python3 -I -B "$P/tests/test_operator_paths.py"
memok test_idle_guard
suite test_idle_guard '^M0E_IDLE_GUARD_TESTS 105/105 OK' python3 -I -B "$P/tests/test_idle_guard.py"
suite test_helper_cleanup '^M0E_HELPER_CLEANUP_TESTS 26/26 OK' python3 -I -B "$P/tests/test_helper_cleanup.py"
# ---- the probe and the launcher's own text, on this PC's GPU (dev/gpurun: the shared lock, memory caps)
chmod -R a+rX "$TB" "$T"
memok mem_dryrun_local
suite mem_dryrun_local '^DRYRUN_LOCAL rc=0 scorer_exit=3 reasons_beyond_dry_run_sizes=\[\]$' env OKC_MEM=6G dev/gpurun python3 -I -B "$P/tests/mem_dryrun_local.py" --stock-tree "$TB" --patched-tree "$T" --out "$WORK/memdry"
memok launcher_parts_local
suite launcher_parts_local '^EV1_LAUNCHER_PARTS_LOCAL 8/8 OK$' env OKC_MEM=6G dev/gpurun python3 -I -B "$P/tests/launcher_parts_local.py" --out "$WORK/e2e"
# ---- the seal's negative control (last: it edits and restores files of this copy)
suite seal_nc '^EV1_SEAL_NC 18/18 OK$' python3 -I -B "$P/tests/seal_nc_ev1.py"
suite seal_check_after '^CHECKED ' python3 -I -B "$P/tools/seal_ev1.py" --check
date -u > "$LOG/finished_utc.txt"
if ((FAILED)); then echo "EV1_SUITES FAIL ($N run)" | tee -a "$LOG/SUMMARY.txt"; exit 1; fi
echo "EV1_SUITES PASS ($N of $N)" | tee -a "$LOG/SUMMARY.txt"
