# shellcheck shell=bash
# REPORT ONLY (v14 additions, Yannic 2026-11-09 ~09:45 and ~09:55 UTC; v15: Sol's re-check of v14, FIX FIRST, both
# findings). Sourced by run_m0e.sh after flow.sh; tests/test_companion.py and tests/test_report_only_isolation.py drive these
# functions with a stub docker and a file clock. Neither step is a verdict input, and neither may cost a verdict its inputs
# or its mandatory time:
#   decode_report_only     s3_run, after Part B's process has EXITED and its records and exit code are on disk, and after
#                          the fetcher is stopped. The decode-width rows run in their OWN process (m0e_probe.py decode),
#                          writing only 25_decode/, under ONE deadline that keeps MANDATORY_RESERVE before HARD_END for
#                          the cleanup and both scorers; with too little spare time it does not start (a finding). Every
#                          record a verdict reads is archived first and compared after; if the report-only process changed
#                          anything, the archive is restored (a finding). A crash, hang or CUDA error there ends in that
#                          process: no verdict-relevant launch follows it, and the cleanup removes its container.
#   companion_report_only  final_verdicts, after verdicts.py wrote VERDICTS.md / verdicts.json, i.e. AFTER the mandatory
#                          cleanup: nothing of the companion runs before it (v14's pre-cleanup snapshot is gone). Only if
#                          the cleanup was verified, the job exit is 0 and verdicts.json says STAGE 2 PASS and PASS
#                          (box/companion.py eligible). The WHOLE step (its own tree build, box/companion_tree.sh, by the
#                          launcher's steps; the file copies; its container; GPU_RUN.md's two pytest commands) has one
#                          deadline, HARD_END - COMP_RESERVE; the reserve is for its teardown, record and report. With too
#                          little time it does not start (a finding). It has no exit; a TERM / INT only stops it.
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
# Caps (s), CLAIMED bases (PREREG section 10).
# MANDATORY_RESERVE: what cleanup() and the two final scorers may take, summed from their own caps in run_m0e.sh and the
#   pinned rp_lib.sh: stop_fetcher 30, two `docker exec rm` 2 x 20, the scratch rm 40 + 10, two chowns and two `docker rm`
#   4 x 20, sudo chown 15, the tree rm 10, the stage 2b `docker ps` 10, rp_verify_cleanup 10 (245), m0e_score.py final 60
#   and verdicts.py 30 (90): 335 s, plus 25 s for their unbounded short steps (du, find, the idle guard stop) = 360 s.
# DECODE_CAP: 20 items x about 1-2 s (layer, banks, FP64 reference, 64 launches; CLAIMED) plus process start; 180 s.
# DECODE_MIN: below this it does not start. COMP_*: v14's (GPU 600 = 7 min x 1.43 of GPU_RUN.md's 5-7 min cold; CPU 120;
#   GPU minimum 300 = the lower estimate); COMP_TREE_CAP for the companion's own tree build (the launcher allows 120 s for its
#   copy); COMP_START_MIN: below this before the companion's deadline it does not start.
MANDATORY_RESERVE=360 DECODE_CAP=180 DECODE_MIN=60
COMP_GPU_CAP=600 COMP_CPU_CAP=120 COMP_PROBE_CAP=30 COMP_CTR_CAP=120 COMP_GPU_MIN=300 COMP_RESERVE=90 COMP_TREE_CAP=180 COMP_START_MIN=120
VERDICT_INPUTS="01_warm 02b_tiny 20_part_b 30_stage3 fetch patch_md5.txt cuda_sha256.txt"
CTREE=""
CCOMP=""
COMP_SIGNAL=0

# ------------------------------------------------------------------------------------- decode rows (REPORT ONLY)
vi_list() {  # the verdict inputs that exist under $RESULTS, each file with its md5, sorted
  local p
  ( cd "$RESULTS" && for p in $VERDICT_INPUTS; do [[ -e "$p" ]] && find "$p" -type f -print0; done | LC_ALL=C sort -z | xargs -0 -r md5sum )
}

decode_report_only() {  # in s3_run, after Part B is saved: its own process, one deadline before the mandatory reserve
  # Worst case, every step at its cap: archive 20 + list 20, the process cap + 25 (outer KILL), pkill 10, list 20, and a
  # restore of 50 (rm 10, tar 20, list 20): cap + 145 s. So the cap is the spare time minus 145 s, and the whole step ends
  # by HARD_END - MANDATORY_RESERVE at the latest.
  local d="$RESULTS/25_decode" left cap t0 rc bk inputs c list
  set +e
  mkdir -p "$d"
  if [[ ! -f "$RESULTS/20_part_b/run/stage_part_b.json" ]]; then
    echo "not run: Part B left no stage record (it did not run)" > "$d/not_run"; set -e; return 0
  fi
  left=$(( HARD_END - MANDATORY_RESERVE - $(rp_now) ))
  cap=$(( left - 145 < DECODE_CAP ? left - 145 : DECODE_CAP ))
  if (( cap < DECODE_MIN )); then
    echo "not run: ${left} s left before the mandatory cleanup and scoring reserve (${MANDATORY_RESERVE} s before HARD_END); it needs $(( DECODE_MIN + 145 )) s" > "$d/not_run"
    set -e; return 0
  fi
  inputs=""; for c in $VERDICT_INPUTS; do [[ -e "$RESULTS/$c" ]] && inputs="$inputs $c"; done
  list="$(declare -f vi_list); RESULTS='$RESULTS'; VERDICT_INPUTS='$VERDICT_INPUTS'; vi_list"
  bk="$(mktemp /tmp/m0e_verdict_inputs_XXXXXX)"
  # shellcheck disable=SC2086
  timeout --signal=KILL 20 tar -cf "$bk" -C "$RESULTS" $inputs && timeout --signal=KILL 20 bash -c "$list" > "$d/verdict_inputs_before.md5"
  if [[ $? != 0 || ! -s "$d/verdict_inputs_before.md5" ]]; then
    echo "not run: the verdict inputs could not be archived first" > "$d/not_run"; rm -f "$bk"; set -e; return 0
  fi
  mkdir -p "$d/run"
  echo "$cap" > "$d/cap"
  t0=$(rp_now)
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    python3 -u "$M0E/box/m0e_probe.py" decode --out "$d/run" --part-b "$RESULTS/20_part_b/run" --budget-s $(( cap - 20 )) \
    > "$d/decode.log" 2>&1
  rc=$?
  echo "$rc" > "$d/exitcode"
  echo $(( $(rp_now) - t0 )) > "$d/seconds"
  if (( rc == 124 || rc == 137 )); then
    timeout --signal=KILL 10 "${EXEC[@]}" pkill -9 -f "m0e_probe.py decode" >/dev/null 2>&1
  fi
  # the verdict inputs must be byte-identical; anything else is undone from the archive (and reported)
  timeout --signal=KILL 20 bash -c "$list" > "$d/verdict_inputs_after.md5"
  if cmp -s "$d/verdict_inputs_before.md5" "$d/verdict_inputs_after.md5"; then
    echo unchanged > "$d/verdict_inputs.txt"
  else
    # shellcheck disable=SC2086
    ( cd "$RESULTS" && timeout --signal=KILL 10 rm -rf $inputs ) && timeout --signal=KILL 20 tar -xf "$bk" -C "$RESULTS" \
      && timeout --signal=KILL 20 bash -c "$list" > "$d/verdict_inputs_restored.md5" \
      && cmp -s "$d/verdict_inputs_before.md5" "$d/verdict_inputs_restored.md5" \
      && echo "RESTORED: the report-only process changed a verdict input; the archive taken before it was put back" > "$d/verdict_inputs.txt" \
      || echo "RESTORE FAILED: a verdict input differs from the archive taken before the report-only process" > "$d/verdict_inputs.txt"
  fi
  rm -f "$bk"
  set -e
  return 0
}

# ------------------------------------------------------------------------------------- companion (REPORT ONLY)
comp_exec() {  # NAME CAP CMD...: one command in the companion container: inner TERM cap, outer KILL; rc, seconds, cap kept
  local name="$1" cap="$2" d="$RESULTS/40_companion" left t0 rc pid
  shift 2
  left=$(( HARD_END - COMP_RESERVE - $(rp_now) - 25 ))
  (( cap > left )) && cap=$left
  if (( cap < 5 )) || ((COMP_SIGNAL)); then echo "skipped: no time left before the companion's deadline, or a signal" > "$d/$name.skipped"; return 0; fi
  echo "$cap" > "$d/$name.cap"
  t0=$(rp_now)
  timeout --signal=KILL $(( cap + 25 )) "${DOCKER[@]}" exec "$CCOMP" timeout --signal=TERM --kill-after=15s "${cap}s" "$@" \
    > "$d/$name.log" 2>&1 &
  pid=$!
  wait "$pid"
  rc=$?
  if ((COMP_SIGNAL)); then kill -KILL "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; rc=143; fi
  echo "$rc" > "$d/$name.rc"
  echo $(( $(rp_now) - t0 )) > "$d/$name.seconds"
  return 0
}

comp_body() {
  local d="$RESULTS/40_companion" f c left cap t0 rc
  left=$(( HARD_END - COMP_RESERVE - $(rp_now) ))
  if (( left < COMP_START_MIN )); then
    echo "not run: ${left} s left before the companion's deadline (HARD_END - ${COMP_RESERVE} s); it needs ${COMP_START_MIN} s" > "$d/not_run"; return 0
  fi
  # its own copy of the patched tree, by the launcher's steps, under one KILL timeout (process group) inside the deadline
  CTREE="$(mktemp -d /tmp/m0e_ctree_XXXXXX)" || { CTREE=""; echo "not run: no directory for the tree copy" > "$d/not_run"; return 0; }
  c=$(( left - 30 < COMP_TREE_CAP ? left - 30 : COMP_TREE_CAP ))
  (( c >= 1 )) || { echo "not run: no time for the companion's tree copy" > "$d/not_run"; return 0; }   # timeout 0 = no limit
  echo "$c" > "$d/tree.cap"
  t0=$(rp_now)
  timeout --signal=KILL "$c" bash "$M0E/box/companion_tree.sh" "$CTREE" "$d" > "$d/tree.log" 2>&1 &
  wait $!
  rc=$?
  echo "$rc" > "$d/tree.rc"
  echo $(( $(rp_now) - t0 )) > "$d/tree.seconds"
  if (( rc != 0 )) || ((COMP_SIGNAL)); then
    echo "not run: the companion's tree copy was not built and verified within ${c} s (tree.rc ${rc}, tree.log)" > "$d/not_run"; return 0
  fi
  for f in $COMP_FILES; do
    install -D -m 0644 "$REPO/$COMP_DIR/$f" "$CTREE/$f" || { echo "not run: could not copy $f into the tree copy" > "$d/not_run"; return 0; }
  done
  install -D -m 0644 "$REPO/$M0E/manifest/a55ab7d5_test_pytest.ini" "$CTREE/test/pytest.ini" \
    || { echo "not run: could not copy test/pytest.ini" > "$d/not_run"; return 0; }
  # shellcheck disable=SC2086
  ( cd "$CTREE" && md5sum $COMP_FILES test/pytest.ini ) > "$d/files.md5" 2>&1
  CCOMP="m0e_comp_$$_$(rp_now)"
  echo "$CCOMP" > "$d/container_name.txt"
  c="$(clip "$COMP_CTR_CAP" $(( HARD_END - COMP_RESERVE )))"
  (( c > 0 )) || { echo "not run: no time left before the companion's deadline" > "$d/not_run"; return 0; }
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
  left=$(( HARD_END - COMP_RESERVE - $(rp_now) - 25 ))
  cap=$(( left < COMP_GPU_CAP ? left : COMP_GPU_CAP ))
  if (( cap < COMP_GPU_MIN )); then
    echo "not started: ${cap} s left before the companion's deadline, the minimum is ${COMP_GPU_MIN} s" > "$d/gpu_not_run"; return 0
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
    if [[ -e "$CTREE" ]]; then echo "left: $CTREE" > "$d/tree_removed.txt"; else echo removed > "$d/tree_removed.txt"; fi
  fi
  return 0
}

companion_report_only() {  # VRC: after verdicts.py (so after the mandatory cleanup); never exits, never changes VRC
  local vrc="$1" d="$RESULTS/40_companion" why c
  COMP_SIGNAL=0
  set +e
  trap 'COMP_SIGNAL=1' INT TERM
  mkdir -p "$d"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$d/started_utc.txt"
  why="$(python3 -I "$M0E/box/companion.py" eligible --results "$RESULTS" --job-exit "$vrc" --cleanup-verified "$CLEANUP_VERIFIED" 2>&1)"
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
