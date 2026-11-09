# shellcheck shell=bash
# REPORT ONLY (v14; Yannic, 2026-11-09 ~09:55 UTC, AskUserQuestion; Sol's re-check of 8c74d628 was FIX FIRST on one item:
# the companion SM90 GPU regression test has never run). Sourced by run_m0e.sh after flow.sh; tests/test_companion.py
# drives these functions with a stub docker. Two steps, both after everything a verdict reads:
#   companion_snapshot     flow.sh, right after s3_run and before the cleanup deletes $TREE: a verified copy of the patched
#                          tree's python/ (the 14 patched files' md5s and the file list equal). Stages 2b and 3 are over;
#                          the companion files are NOT added here.
#   companion_report_only  final_verdicts, after verdicts.py wrote VERDICTS.md / verdicts.json and before the exit: only if
#                          the cleanup was verified, the job exit is 0 and verdicts.json says STAGE 2 PASS and PASS
#                          (box/companion.py eligible). It adds the companion's 8 test files and a55ab7d5's test/pytest.ini
#                          to the copy, starts its OWN container from the judge image (the copy read-only with PYTHONPATH
#                          on it; only 40_companion/ writable; a fresh TORCH_EXTENSIONS_DIR, so cold builds as in CI), runs
#                          GPU_RUN.md's two pytest commands (the CPU files with CUDA hidden, then the GPU file), each under
#                          its own hard timeout clipped to HARD_END minus a reserve, removes the container and the copy,
#                          and writes 40_companion/companion.json and REPORT_ONLY.md.
# It never changes either verdict or the job exit: it starts after verdicts.json exists, it has no exit (every path returns
# 0), and a TERM / INT during it only stops it (final_verdicts then exits with the verdicts' code).
COMP_DIR="serving/m0e_reshape_20261109_v4_companion"
COMP_FILES="test/registered/kernels/ops/moe/test_muse_spark_wgs.py
test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py
test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py
test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py
test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py
test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py
test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py
test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
COMP_GPU_TEST="test/registered/kernels/ops/moe/test_muse_spark_wgs.py"
COMP_CPU_TESTS="test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
# Caps (s), CLAIMED. GPU: the companion's own estimate is 5-7 min cold (three cold builds about 3.3 min; est_time=360 is
# registered; GPU_RUN.md "Runtime and cost"); 600 s = 7 min x 1.43. CPU: "takes seconds" (GPU_RUN.md); 120 s.
# COMP_GPU_MIN: the GPU run does not start with less than the companion's lower estimate (5 min) left.
# COMP_RESERVE: kept before HARD_END for the teardown, the record and the report (each clipped to HARD_END itself).
COMP_GPU_CAP=600 COMP_CPU_CAP=120 COMP_PROBE_CAP=30 COMP_CTR_CAP=120 COMP_GPU_MIN=300 COMP_RESERVE=90
CTREE=""
CCOMP=""
COMP_SIGNAL=0

companion_snapshot() {  # after s3_run, before final_cleanup: a verified copy of the patched tree (python/ only)
  local d="$RESULTS/40_companion" a b
  CTREE=""
  ((S3_RAN)) || return 0
  set +e
  mkdir -p "$d"
  CTREE="$(mktemp -d /tmp/m0e_ctree_XXXXXX)"
  a="$(cd "$TREE" 2>/dev/null && find python -name __pycache__ -prune -o \( -type f -o -type l \) -print | LC_ALL=C sort)"
  if [[ -n "$CTREE" ]] && bounded 120 cp -a "$TREE/python" "$CTREE/" \
      && ( cd "$CTREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) >/dev/null 2>&1; then
    b="$(cd "$CTREE" && find python -name __pycache__ -prune -o \( -type f -o -type l \) -print | LC_ALL=C sort)"
    if [[ -n "$a" && "$a" == "$b" ]]; then echo "ok $CTREE" > "$d/snapshot.txt"; set -e; return 0; fi
  fi
  echo "failed (copy, tree_m0e.md5 or file list)" > "$d/snapshot.txt"
  [[ -n "$CTREE" ]] && rm -rf "$CTREE"
  CTREE=""
  set -e
  return 0
}

comp_exec() {  # NAME CAP CMD...: one command in the companion container: inner TERM cap, outer KILL; rc, seconds, cap kept
  local name="$1" cap="$2" d="$RESULTS/40_companion" left t0 rc pid
  shift 2
  left=$(( HARD_END - COMP_RESERVE - $(date +%s) - 25 ))
  (( cap > left )) && cap=$left
  if (( cap < 5 )) || ((COMP_SIGNAL)); then echo "skipped: no time left before the hard-end reserve, or a signal" > "$d/$name.skipped"; return 0; fi
  echo "$cap" > "$d/$name.cap"
  t0=$(date +%s)
  timeout --signal=KILL $(( cap + 25 )) "${DOCKER[@]}" exec "$CCOMP" timeout --signal=TERM --kill-after=15s "${cap}s" "$@" \
    > "$d/$name.log" 2>&1 &
  pid=$!
  wait "$pid"
  rc=$?
  if ((COMP_SIGNAL)); then kill -KILL "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=143; fi
  echo "$rc" > "$d/$name.rc"
  echo $(( $(date +%s) - t0 )) > "$d/$name.seconds"
  return 0
}

comp_body() {
  local d="$RESULTS/40_companion" f c left cap
  for f in $COMP_FILES; do
    install -D -m 0644 "$REPO/$COMP_DIR/$f" "$CTREE/$f" || { echo "not run: could not copy $f into the tree copy" > "$d/not_run"; return 0; }
  done
  install -D -m 0644 "$REPO/$M0E/manifest/a55ab7d5_test_pytest.ini" "$CTREE/test/pytest.ini" \
    || { echo "not run: could not copy test/pytest.ini" > "$d/not_run"; return 0; }
  # shellcheck disable=SC2086
  ( cd "$CTREE" && md5sum $COMP_FILES test/pytest.ini ) > "$d/files.md5" 2>&1
  CCOMP="m0e_comp_$$_$(date +%s)"
  echo "$CCOMP" > "$d/container_name.txt"
  c="$(clip "$COMP_CTR_CAP" $(( HARD_END - COMP_RESERVE )))"
  (( c > 0 )) || { echo "not run: no time left before the hard-end reserve" > "$d/not_run"; return 0; }
  timeout --signal=KILL "$c" "${DOCKER[@]}" run -d --pull=never --name "$CCOMP" --gpus all \
    -v "$CTREE:$CTREE:ro" -v "$d:$d" -w "$CTREE" -e PYTHONPATH="$CTREE/python" -e TORCH_EXTENSIONS_DIR=/tmp/m0e_companion_ext \
    "$IMAGE" sleep infinity > "$d/container_id.txt" 2> "$d/container_run.err" \
    || { echo "not run: the companion container did not start (container_run.err)" > "$d/not_run"; return 0; }
  comp_exec pytest_version "$COMP_PROBE_CAP" python3 -c "import pytest; print(pytest.__version__)"
  [[ "$(cat "$d/pytest_version.rc" 2>/dev/null)" == 0 ]] \
    || { echo "not run: pytest is not importable in the judge image (pytest_version.log); nothing was installed" > "$d/not_run"; return 0; }
  # GPU_RUN.md: the seven CPU files against the real modules, CUDA hidden (seconds), then the GPU file (141 cases, cold builds)
  # shellcheck disable=SC2086
  comp_exec cpu_companion "$COMP_CPU_CAP" env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider \
    --junitxml="$d/cpu_companion.xml" $COMP_CPU_TESTS
  ((COMP_SIGNAL)) && return 0
  left=$(( HARD_END - COMP_RESERVE - $(date +%s) - 25 ))
  cap=$(( left < COMP_GPU_CAP ? left : COMP_GPU_CAP ))
  if (( cap < COMP_GPU_MIN )); then
    echo "not started: ${cap} s left before the hard-end reserve, the minimum is ${COMP_GPU_MIN} s" > "$d/gpu_not_run"; return 0
  fi
  comp_exec gpu_companion "$cap" env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider \
    --junitxml="$d/gpu_companion.xml" "$COMP_GPU_TEST"
  return 0
}

comp_teardown() {  # each step clipped to HARD_END (the reserve is for this)
  local d="$RESULTS/40_companion" c out
  if [[ -n "$CCOMP" ]]; then
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$CCOMP" chown -R "$(id -u):$(id -g)" "$d" >/dev/null 2>&1
    c="$(clip 30)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$CCOMP" >/dev/null 2>&1
    c="$(clip 10)"
    if (( c > 0 )) && out="$(timeout --signal=KILL "$c" "${DOCKER[@]}" ps -a -q --filter "name=^${CCOMP}\$" 2>/dev/null)" && [[ -z "$out" ]]; then
      echo absent > "$d/container_final.txt"
    else
      echo PRESENT_OR_UNKNOWN > "$d/container_final.txt"
    fi
  fi
  if [[ -n "$(find "$d" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
    c="$(clip 15)"; (( c > 0 )) && timeout --signal=KILL "$c" sudo -n chown -R "$(id -u):$(id -g)" "$d" 2>/dev/null
  fi
  if [[ -n "$CTREE" && -d "$CTREE" ]]; then
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" rm -rf "$CTREE" 2>/dev/null
    if [[ -e "$CTREE" ]]; then echo "left: $CTREE" > "$d/snapshot_removed.txt"; else echo removed > "$d/snapshot_removed.txt"; fi
  fi
  return 0
}

companion_report_only() {  # VRC: after verdicts.py; never exits, never changes VRC
  local vrc="$1" d="$RESULTS/40_companion" why c
  COMP_SIGNAL=0
  set +e
  trap 'COMP_SIGNAL=1' INT TERM
  mkdir -p "$d"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$d/started_utc.txt"
  why="$(python3 -I "$M0E/box/companion.py" eligible --results "$RESULTS" --job-exit "$vrc" --cleanup-verified "$CLEANUP_VERIFIED" \
    --snapshot "$CTREE" 2>&1)"
  echo "[m0e] companion GPU test (report only): $why"
  if [[ "$why" == RUN ]]; then comp_body; else printf '%s\n' "$why" > "$d/not_run"; fi
  comp_teardown
  c="$(clip 30)"; (( c > 0 )) && timeout --signal=KILL "$c" python3 -I "$M0E/box/companion.py" record --results "$RESULTS" \
    --job-exit "$vrc" --cleanup-verified "$CLEANUP_VERIFIED" > "$d/record.log" 2>&1
  c="$(clip 30)"; (( c > 0 )) && timeout --signal=KILL "$c" python3 -I "$M0E/box/companion.py" report --results "$RESULTS" 2>&1 \
    | tee "$d/report.log"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$d/ended_utc.txt"
  trap - INT TERM
  set -e
  return 0
}
