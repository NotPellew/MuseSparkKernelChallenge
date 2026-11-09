# shellcheck shell=bash
# M0e REPORT-ONLY job for patch 8c74d628 (serving/m0e_reportonly_20261109_v2, PREREG.md): the launcher's steps. Sourced by
# box/run_ro.sh after the pinned rp_lib.sh (rp_now, clip, proc_start, same_proc, signal_bound, watchdog, rp_verify_cleanup).
# tests/test_ro_lib.py drives every function here with stub commands (docker, python3, nvidia-smi, md5sum, ...) and a file
# clock (rp_now). No VM, price, okc or git action; no verdict: the summary (box/ro_summary.py) is COMPLETE / INCOMPLETE plus
# findings, for Yannic and the reviewers.
#
# The rules (PREREG.md section 4; Sol's re-checks of the main job's report-only steps, v14 and v15):
#   R1 every external command runs under a KILL timeout that ends by an ABSOLUTE deadline (ro_t, ro_bg, ro_cexec). The
#      timeout is computed from the clock right before that command, never from a value computed before an earlier step
#      (v15 finding 2: a stale `left`); directory and temp-file creation, copies, comparisons and installs included.
#   R2 the final cleanup and the summary are reserved FIRST: no observation step runs past CLEAN_AT = HARD_END -
#      RO_FINAL_RESERVE. The companion's minimum window is reserved before the decode step starts; each step's teardown is
#      reserved inside its own window.
#   R3 a step that cannot fit is not started (recorded; a finding; INCOMPLETE). Nothing is retried.
#   R4 nothing is deleted that this job did not create: only its own scratch, tree and containers, by the names it recorded.
#      There is no archive and no restore (v15 finding 1): this job holds no other job's records.
#   R5 a TERM / INT goes straight to the cleanup: every command runs in the background and is waited for, so the trap runs
#      at once (inside a command substitution it waits for that short command, at most its cap); during the cleanup a signal
#      is only recorded.
#   R6 (v2; Sol's re-check of the first packet, blocker 1) every host child runs in its OWN session (`setsid`, recorded with
#      its start time in RO_SESS_FILE): timeout's process group, its children and grandchildren all stay in it. The cleanup
#      KILLs every live process of every recorded session (the running step's first, at once), waits, and VERIFIES each
#      session empty (from /proc); a process it cannot see gone is a finding and the cleanup is NOT verified (exit 6). The
#      watchdog is stopped only after a verified cleanup, and its end is verified too. Container processes are under the
#      container-level kill (`docker rm -f`, then the daemon is asked).
#
# Caps (s). Bases: MEASURED in the main job's results (PREREG.md section 7 cites them: SC6 build 53.5 s, 20 items of
# 1.3 s each with all their checks, the 18.1-GB fetch 62.1 s); the companion's GPU file 5-7 min cold (GPU_RUN.md, CLAIMED).
RO_FINAL_RESERVE=200     # ro_cleanup at every cap: 188 s (listed there) + 12 s for builtins and process starts
RO_SETUP_CAP=150         # the whole setup (pins, base tree md5, preflight, tree build): expected 20-60 s
RO_KILL_MARGIN=20        # the outer KILL lies this far after a container command's inner TERM cap (kill-after 10 s inside)
RO_DEC_CTR=30 RO_DEC_CHECK=15 RO_DEC_RUN_CAP=240 RO_DEC_RUN_MIN=90 RO_DEC_TEARDOWN=85
RO_DEC_WINDOW=$(( RO_DEC_CTR + 2 * RO_DEC_CHECK + RO_DEC_RUN_CAP + RO_DEC_TEARDOWN ))          # 385
RO_COMP_CTR=30 RO_COMP_PROBE=20 RO_COMP_CPU_CAP=120 RO_COMP_CPU_MIN=20 RO_COMP_GPU_CAP=600 RO_COMP_GPU_MIN=300 RO_COMP_TEARDOWN=45
RO_COMP_MIN_WINDOW=$(( RO_COMP_CTR + RO_COMP_PROBE + 60 + RO_COMP_GPU_MIN + RO_COMP_TEARDOWN ))  # 455: reserved before decode
RO_GPU_TEST="test/registered/kernels/ops/moe/test_muse_spark_wgs.py"
RO_CPU_TESTS="test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
RO_CUDA_SHA=b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9
RO_CHILD=""
RO_IN_CLEANUP=0
RO_LATE_SIGNAL=0
DEC_NAME=""
COMP_NAME=""
FETCH_SUB_PID=""
FETCH_SUB_START=""

ro_log() { echo "[ro] $(date -u +%H:%M:%S) $*"; }

ro_left() { echo $(( $1 - $(rp_now) )); }   # END -> seconds left (may be negative)

ro_sess_rec() {  # PID LABEL: record a session this launcher started (its leader's pid = the session id, and its start time)
  printf '%s %s %s\n' "$1" "$(proc_start "$1")" "$2" >> "$RO_SESS_FILE" 2>/dev/null
}

ro_sess_live() {  # SID: the pids of live (not zombie) processes whose session is SID (/proc; builtins only)
  local f s r st sid p
  for f in /proc/[0-9]*/stat; do
    read -r s 2>/dev/null < "$f" || continue
    r="${s##*) }"
    read -r st _ _ sid _ <<< "$r"
    [[ "$sid" == "$1" && "$st" != Z ]] || continue
    p="${f#/proc/}"
    echo "${p%/stat}"
  done
}

ro_sess_kill() {  # SID: KILL every live process of session SID (a sudo-run docker client is root's: sudo -n kill then)
  local p
  for p in $(ro_sess_live "$1"); do
    kill -KILL "$p" 2>/dev/null || timeout --signal=KILL 5 sudo -n kill -KILL "$p" 2>/dev/null
  done
}

SESS_OK=0
RO_EARLY=""
ro_sweep() {  # LABEL END: every recorded session: KILL its live processes, wait (at most 5 s, by END), verify it empty.
  # Writes RESULTS/host_sessions_LABEL.txt (first line: totals) when RESULTS exists; SESS_OK=1 only if every session is empty.
  local label="$1" end="$2" sid st lb n m=0 k=0 still=0 t left body="" total=0
  SESS_OK=1
  if [[ ! -f "${RO_SESS_FILE:-}" ]]; then SESS_OK=0; body="no session record ($RO_SESS_FILE)"$'\n'
  else
    while read -r sid st lb; do
      [[ "$sid" =~ ^[0-9]+$ ]] || continue
      total=$(( total + 1 ))
      if [[ -n "$st" && -e "/proc/$sid" ]] && ! same_proc "$sid" "$st"; then body+="$sid $lb reused=skipped"$'\n'; continue; fi
      left="$(ro_sess_live "$sid")"
      [[ -z "$left" ]] && continue
      m=$(( m + 1 ))
      set -- $left
      n=$#
      k=$(( k + n ))
      ro_sess_kill "$sid"
      t=0
      while [[ -n "$(ro_sess_live "$sid")" ]] && (( t < 25 )) && (( $(rp_now) < end )); do sleep 0.2; t=$(( t + 1 )); done
      left="$(ro_sess_live "$sid")"
      if [[ -n "$left" ]]; then SESS_OK=0; still=$(( still + 1 )); body+="$sid $lb killed=$n result=still_running pids=$(echo $left)"$'\n'
      else body+="$sid $lb killed=$n result=gone"$'\n'; fi
    done < "$RO_SESS_FILE"
  fi
  if [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]]; then
    printf 'sessions=%s live=%s killed=%s still_running=%s ok=%s\n%s%s' "$total" "$m" "$k" "$still" "$SESS_OK" "$RO_EARLY" "$body" \
      > "$RESULTS/host_sessions_$label.txt"
  fi
  return 0
}

ro_t() {  # END CAP CMD...: a host command in its own recorded session (R6), KILL timeout min(CAP, END - now - 1), waited
  # for (R5); its stdout / stderr are the caller's; rc 124 unrun if < 1 s is left
  local end="$1" cap="$2" c rc pid
  shift 2
  c=$(( end - $(rp_now) - 1 ))
  (( c > cap )) && c=$cap
  (( c >= 1 )) || return 124
  setsid timeout --signal=KILL "$c" "$@" &
  pid=$!
  ro_sess_rec "$pid" "${1##*/}"
  RO_CHILD=$pid
  wait "$pid"
  rc=$?
  RO_CHILD=""
  return "$rc"
}

ro_bg() {  # END CAP OUT CMD...: as ro_t, with stdout and stderr to OUT
  local end="$1" cap="$2" out="$3" c rc
  shift 3
  c=$(( end - $(rp_now) - 1 ))
  (( c > cap )) && c=$cap
  (( c >= 1 )) || return 124
  setsid timeout --signal=KILL "$c" "$@" > "$out" 2>&1 &
  RO_CHILD=$!
  ro_sess_rec "$RO_CHILD" "${1##*/}"
  wait "$RO_CHILD"
  rc=$?
  RO_CHILD=""
  return "$rc"
}

ro_cexec() {  # DIR NAME END CAP CMD...: one command in container $CNAME: inner TERM cap, outer KILL ending by END; writes
  # DIR/NAME.cap .rc .seconds .log; DIR/NAME.skipped (rc 124, unrun) when less than 5 s would be left for it
  local d="$1" name="$2" end="$3" cap="$4" c t0 rc
  shift 4
  c=$(( end - $(rp_now) - 1 ))
  (( c > cap + RO_KILL_MARGIN )) && c=$(( cap + RO_KILL_MARGIN ))
  if (( c - RO_KILL_MARGIN < 5 )); then
    echo "skipped: $(( c > 0 ? c : 0 )) s left before the step's deadline (needs at least $(( RO_KILL_MARGIN + 5 )) s)" > "$d/$name.skipped"
    return 124
  fi
  echo $(( c - RO_KILL_MARGIN )) > "$d/$name.cap"
  t0=$(rp_now)
  setsid timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$CNAME" timeout --signal=TERM --kill-after=10s "$(( c - RO_KILL_MARGIN ))s" "$@" \
    > "$d/$name.log" 2>&1 &
  RO_CHILD=$!
  ro_sess_rec "$RO_CHILD" "exec:$name"
  wait "$RO_CHILD"
  rc=$?
  RO_CHILD=""
  echo "$rc" > "$d/$name.rc"
  echo $(( $(rp_now) - t0 )) > "$d/$name.seconds"
  return "$rc"
}

ro_readf() { local x; { read -r x < "$1"; } 2>/dev/null && echo "$x" || echo none; }   # FILE: its first line, or "none" (builtin)

ro_outcome() { printf '%s\n' "$2" > "$1/outcome.txt"; ro_log "$(basename "$1"): $2"; }

ro_env() { printf '%s=%s\n' "$1" "$2" >> "$RESULTS/batch_env.txt"; }

# ------------------------------------------------------------------------------------------ setup (R1: one deadline)
ro_tree() {  # the patched tree + the companion's test files, by box/ro_tree.sh under one KILL timeout (its process group)
  local d="$RESULTS/00_setup" rc t0
  t0=$(rp_now)
  ro_bg "$SETUP_END" 120 "$d/tree.log" bash "$PK/box/ro_tree.sh" "$TREE" "$d"   # timeout KILLs its process group
  rc=$?
  echo "$rc" > "$d/tree.rc"
  echo $(( $(rp_now) - t0 )) > "$d/tree.seconds"
  return "$rc"
}

ro_fetch_start() {  # the 20 items' weights, host side, tokenless (the pinned hfrange.py, the main job's plan and mirror)
  local deadline fe
  deadline=$(( CLEAN_AT - RO_COMP_MIN_WINDOW - RO_DEC_TEARDOWN - 10 ))   # the latest decode work end, minus 10 s
  fe=$(( deadline + 20 - $(rp_now) ))
  (( fe >= 30 )) || { echo "not started: ${fe} s left before the decode step's latest end" > "$RESULTS/fetch/not_started"; return 1; }
  echo "$deadline" > "$RESULTS/fetch/deadline_epoch"
  # its own recorded session (R6): the shell, timeout's group and the fetcher all stay in it
  setsid bash -c 'timeout --signal=TERM --kill-after=5 "$1" python3 -I "$2/box/hfrange.py" fetch --plan "$3" \
      --manifest "$2/manifest/PINNED_MANIFEST.json" --scratch "$4" --state-dir "$5" --cap-bytes 25000000000 \
      --deadline-epoch "$6" --workers 8 --rps 6 > "$5/fetcher.log" 2>&1; echo $? > "$5/fetcher.exitcode"' \
    fetcher "$fe" "$RPB" "$PK/manifest/fetch_plan.json" "$SCRATCH" "$RESULTS/fetch" "$deadline" &
  FETCH_SUB_PID=$!
  FETCH_SUB_START="$(proc_start "$FETCH_SUB_PID")"
  ro_sess_rec "$FETCH_SUB_PID" fetcher
  return 0
}

ro_fetch_stop() {  # END: TERM the fetcher (identity-bound: hfrange's own pid file, and our subshell), up to 10 s, then KILL
  local end="$1" pid="" st=""
  { read -r pid st < "$RESULTS/fetch/fetcher.pid"; } 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  signal_bound TERM "$FETCH_SUB_PID" "$FETCH_SUB_START"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    (( $(ro_left "$end") > 1 )) || break
    same_proc "$pid" "$st" || same_proc "$FETCH_SUB_PID" "$FETCH_SUB_START" || break
    ro_t "$end" 1 sleep 1
  done
  signal_bound KILL "$pid" "$st"
  signal_bound KILL "$FETCH_SUB_PID" "$FETCH_SUB_START"
  if same_proc "$pid" "$st" || same_proc "$FETCH_SUB_PID" "$FETCH_SUB_START"; then echo running > "$RESULTS/fetch/stopped.txt"
  else echo stopped > "$RESULTS/fetch/stopped.txt"; fi
}

ro_scratch_remove() {  # END: the weight scratch this job created (R4), host side (the containers mount it read only)
  local end="$1"
  [[ -n "${SCRATCH:-}" && -e "$SCRATCH" ]] || { [[ -n "${SCRATCH:-}" ]] && echo "scratch_removed=yes" > "$RESULTS/scratch_removed.txt"; return 0; }
  ro_t "$end" 20 rm -rf "$SCRATCH" 2>/dev/null || ro_t "$end" 10 sudo -n rm -rf "$SCRATCH" 2>/dev/null || true
  if [[ -e "$SCRATCH" ]]; then echo "scratch_removed=NO ($SCRATCH)" > "$RESULTS/scratch_removed.txt"
  else echo "scratch_removed=yes" > "$RESULTS/scratch_removed.txt"; fi
}

ro_ctr_teardown() {  # DIR NAME END: the step's records back to our uid, the container removed, its absence asked of the daemon
  local d="$1" n="$2" end="$3" out
  [[ -n "$n" ]] || return 0
  ro_t "$end" 15 "${DOCKER[@]}" exec "$n" chown -R "$(id -u):$(id -g)" "$d" >/dev/null 2>&1 || true
  ro_t "$end" 20 "${DOCKER[@]}" rm -f "$n" > "$d/container_rm.log" 2>&1
  echo $? > "$d/container_rm.rc"
  if out="$(ro_t "$end" 10 "${DOCKER[@]}" ps -a -q --filter "name=^${n}\$" 2>/dev/null)" && [[ -z "$out" ]]; then
    echo absent > "$d/container_final.txt"
  else
    echo PRESENT_OR_UNKNOWN > "$d/container_final.txt"
  fi
}

# ------------------------------------------------------------------------------------------ 10_decode (report only)
ro_decode() {
  local d="$RESULTS/10_decode" end work rc cap t0 lim
  end=$(( $(rp_now) + RO_DEC_WINDOW ))
  lim=$(( CLEAN_AT - RO_COMP_MIN_WINDOW ))            # R2: the companion's minimum window is reserved first
  (( end > lim )) && end=$lim
  work=$(( end - RO_DEC_TEARDOWN ))                   # R2: the step's own teardown is reserved inside its window
  ro_t "$work" 5 mkdir -p "$d" || { ro_log "decode: could not create $d"; return 0; }
  echo "start_epoch=$(rp_now) end_epoch=$end work_end_epoch=$work" > "$d/window.txt"
  if (( $(ro_left "$work") < RO_DEC_CTR + RO_DEC_RUN_MIN + RO_KILL_MARGIN )); then
    ro_outcome "$d" "not run: $(ro_left "$work") s left in the decode window (needs $(( RO_DEC_CTR + RO_DEC_RUN_MIN + RO_KILL_MARGIN )) s)"
    return 0
  fi
  DEC_NAME="m0e_ro_dec_$$_$(rp_now)"
  CNAME="$DEC_NAME"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  ro_env container_decode "$CNAME"
  echo "$CNAME" > "$d/container_name.txt"
  # Mounts: this packet and the pinned realprobe directory (read only; NOT the repo, so the box's other results, the main
  # job's among them, are not visible), this step's own record dir, the fetch state (read only), the tree, the scratch.
  ro_t "$work" "$RO_DEC_CTR" "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
    -v "$REPO/$PK:$REPO/$PK:ro" -v "$REPO/$RPB:$REPO/$RPB:ro" -v "$RESULTS/10_decode:$RESULTS/10_decode" \
    -v "$RESULTS/fetch:$RESULTS/fetch:ro" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO/$PK" \
    -e PYTHONPATH="$TREE/python" -e PYTHONDONTWRITEBYTECODE=1 \
    -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" "$IMAGE" sleep infinity > "$d/container_id.txt" 2> "$d/container_run.err"
  rc=$?
  echo "$rc" > "$d/container_run.rc"
  if (( rc != 0 )); then ro_outcome "$d" "not run: the decode container did not start (rc $rc)"; ro_dec_teardown "$d" "$end"; return 0; fi
  ro_cexec "$d" cuda_sha "$work" "$RO_DEC_CHECK" python3 -c "import hashlib, sglang.srt.layers.moe.muse_spark_wgs.build as b; \
print(hashlib.sha256(b.cuda_source().encode()).hexdigest())"
  if [[ "$(cat "$d/cuda_sha.log" 2>/dev/null)" != "$RO_CUDA_SHA" ]]; then
    ro_outcome "$d" "not run: the container's assembled CUDA is not the patch's (cuda_sha.log; want ${RO_CUDA_SHA:0:8})"
    ro_dec_teardown "$d" "$end"; return 0
  fi
  ro_cexec "$d" build_dirs "$work" "$RO_DEC_CHECK" python3 -c "import glob, os; from torch.utils.cpp_extension import \
get_default_build_root as r; root = r(); hits = glob.glob(os.path.join(root, 'sgl_muse_wgs_moe_*')) + \
glob.glob(os.path.join(root, '*', 'sgl_muse_wgs_moe_*')); print('ROOT', root); [print('HIT', h) for h in hits]; print('CHECKED')"
  if ! grep -qx CHECKED "$d/build_dirs.log" 2>/dev/null || grep -q '^HIT ' "$d/build_dirs.log" 2>/dev/null; then
    ro_outcome "$d" "not run: the fresh container has an M0e build directory, or the check did not complete (build_dirs.log)"
    ro_dec_teardown "$d" "$end"; return 0
  fi
  cap=$(( work - $(rp_now) - RO_KILL_MARGIN - 1 ))   # R1: from the clock now, after the container and both checks
  (( cap > RO_DEC_RUN_CAP )) && cap=$RO_DEC_RUN_CAP
  if (( cap < RO_DEC_RUN_MIN )); then
    ro_outcome "$d" "not run: ${cap} s left for the decode process (minimum ${RO_DEC_RUN_MIN} s)"
    ro_dec_teardown "$d" "$end"; return 0
  fi
  t0=$(rp_now)
  ro_cexec "$d" probe "$work" "$cap" python3 -u "$REPO/$PK/box/ro_probe.py" decode --out "$d/run" --budget-s $(( cap - 15 ))
  rc=$?
  ro_outcome "$d" "ran: the decode process exited $rc after $(( $(rp_now) - t0 )) s (cap ${cap} s)"
  ro_dec_teardown "$d" "$end"
  return 0
}

ro_dec_teardown() {  # DIR END: container, then the fetcher and the weight scratch (no longer needed; R4: ours only)
  ro_ctr_teardown "$1" "$DEC_NAME" "$2"
  ro_fetch_stop "$2"
  ro_scratch_remove "$2"
}

# ------------------------------------------------------------------------------------------ 20_companion (report only)
ro_companion() {
  local d="$RESULTS/20_companion" end work rc cap left
  ro_t "$CLEAN_AT" 5 mkdir -p "$d" || { ro_log "companion: could not create $d"; return 0; }
  end=$CLEAN_AT                                       # R2: the final reserve begins here
  work=$(( end - RO_COMP_TEARDOWN ))
  echo "start_epoch=$(rp_now) end_epoch=$end work_end_epoch=$work" > "$d/window.txt"
  if [[ -n "$DEC_NAME" && "$(cat "$RESULTS/10_decode/container_final.txt" 2>/dev/null)" != absent ]]; then
    ro_outcome "$d" "not run: the decode container $DEC_NAME is not confirmed removed (the GPU may still be held)"; return 0
  fi
  if [[ "$(cat "$RESULTS/00_setup/tree.rc" 2>/dev/null)" != 0 ]]; then ro_outcome "$d" "not run: the tree was not built and verified"; return 0; fi
  left=$(ro_left "$work")
  if (( left < RO_COMP_CTR + RO_COMP_PROBE + RO_COMP_GPU_MIN + 2 * RO_KILL_MARGIN )); then
    ro_outcome "$d" "not run: ${left} s left in the companion window (needs $(( RO_COMP_CTR + RO_COMP_PROBE + RO_COMP_GPU_MIN + 2 * RO_KILL_MARGIN )) s)"
    return 0
  fi
  COMP_NAME="m0e_ro_comp_$$_$(rp_now)"
  CNAME="$COMP_NAME"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  ro_env container_companion "$CNAME"
  echo "$CNAME" > "$d/container_name.txt"
  ro_t "$work" "$RO_COMP_CTR" "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
    -v "$TREE:$TREE:ro" -v "$d:$d" -w "$TREE" -e PYTHONPATH="$TREE/python" -e PYTHONDONTWRITEBYTECODE=1 \
    -e TORCH_EXTENSIONS_DIR=/tmp/m0e_ro_companion_ext "$IMAGE" sleep infinity > "$d/container_id.txt" 2> "$d/container_run.err"
  rc=$?
  echo "$rc" > "$d/container_run.rc"
  if (( rc != 0 )); then ro_outcome "$d" "not run: the companion container did not start (rc $rc)"; ro_ctr_teardown "$d" "$COMP_NAME" "$end"; return 0; fi
  ro_cexec "$d" pytest_version "$work" "$RO_COMP_PROBE" python3 -c "import pytest; print(pytest.__version__)"
  if [[ "$(cat "$d/pytest_version.rc" 2>/dev/null)" != 0 ]]; then
    ro_outcome "$d" "not run: pytest is not importable in the judge image (pytest_version.log); nothing was installed"
    ro_ctr_teardown "$d" "$COMP_NAME" "$end"; return 0
  fi
  # GPU_RUN.md: the seven CPU files against the real modules with CUDA hidden (seconds), then the GPU file (141 cases, cold)
  cap=$(( work - $(rp_now) - RO_COMP_GPU_MIN - 2 * RO_KILL_MARGIN - 1 ))   # R1/R2: leaves the GPU run its minimum
  (( cap > RO_COMP_CPU_CAP )) && cap=$RO_COMP_CPU_CAP
  if (( cap >= RO_COMP_CPU_MIN )); then
    # shellcheck disable=SC2086
    ro_cexec "$d" cpu_companion "$work" "$cap" env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider \
      --junitxml="$d/cpu_companion.xml" $RO_CPU_TESTS
  else
    echo "skipped: ${cap} s for the CPU files would leave the GPU file less than its ${RO_COMP_GPU_MIN} s minimum" > "$d/cpu_companion.skipped"
  fi
  cap=$(( work - $(rp_now) - RO_KILL_MARGIN - 1 ))
  (( cap > RO_COMP_GPU_CAP )) && cap=$RO_COMP_GPU_CAP
  if (( cap < RO_COMP_GPU_MIN )); then
    echo "not started: ${cap} s left before the companion's work end, the minimum is ${RO_COMP_GPU_MIN} s" > "$d/gpu_companion.skipped"
  else
    ro_cexec "$d" gpu_companion "$work" "$cap" env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider \
      --junitxml="$d/gpu_companion.xml" "$RO_GPU_TEST"
  fi
  ro_outcome "$d" "ran: CPU exit $(ro_readf "$d/cpu_companion.rc"), GPU exit $(ro_readf "$d/gpu_companion.rc")"
  ro_ctr_teardown "$d" "$COMP_NAME" "$end"
  return 0
}

# ------------------------------------------------------------------------------------------ cleanup (reserved first)
# Every command clipped to CLEAN_END = HARD_END - 20; the summary to HARD_END - 16 (the watchdog acts at HARD_END - 15).
# Caps at worst: fetcher 11, a container left (chown 15, rm 20, ps 10) 45, scratch 20 + 10, sudo chown 15, tree 15, the two
# recorded names asked again 2 x 8, rp_verify_cleanup 10, idle guard stop 10, the session sweep 8 (5 s of waiting + its
# /proc scans and kills), the watchdog's stop 3, summary 25: 188 s (RO_FINAL_RESERVE 200).
CLEANUP_VERIFIED=0
ro_cleanup() {
  local n c out ok=1 ce=$(( HARD_END - 20 )) i=""
  RO_IN_CLEANUP=1
  trap 'RO_LATE_SIGNAL=1' INT TERM
  trap - EXIT
  if [[ -n "$RO_CHILD" ]]; then   # the running step's WHOLE session, at once (R6), recorded for the sweep's receipt
    set -- $(ro_sess_live "$RO_CHILD")
    ro_sess_kill "$RO_CHILD"
    RO_EARLY="$RO_CHILD early_kill killed=$#"$'\n'
    RO_CHILD=""
  fi
  if [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$RESULTS/cleanup_started_utc.txt"
    ro_fetch_stop "$ce"
    for n in "$DEC_NAME" "$COMP_NAME"; do
      [[ -n "$n" ]] || continue
      out="$(ro_t "$ce" 8 "${DOCKER[@]}" ps -a -q --filter "name=^${n}\$" 2>/dev/null)" && [[ -z "$out" ]] && continue
      ro_t "$ce" 15 "${DOCKER[@]}" exec "$n" chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
      ro_t "$ce" 20 "${DOCKER[@]}" rm -f "$n" >/dev/null 2>&1 || true
    done
    ro_scratch_remove "$ce"
    if [[ -n "$(ro_t "$ce" 5 find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
      ro_t "$ce" 15 sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
    fi
    if [[ -n "${TREE:-}" && -e "${TREE:-}" ]]; then
      ro_t "$ce" 15 rm -rf "$TREE" 2>/dev/null || true
      [[ -e "$TREE" ]] && echo "left: $TREE" > "$RESULTS/tree_removed.txt" || echo removed > "$RESULTS/tree_removed.txt"
    fi
    : > "$RESULTS/containers_final.txt"
    for n in "$DEC_NAME" "$COMP_NAME"; do
      [[ -n "$n" ]] || continue
      if out="$(ro_t "$ce" 8 "${DOCKER[@]}" ps -a -q --filter "name=^${n}\$" 2>/dev/null)" && [[ -z "$out" ]]; then
        echo "$n absent" >> "$RESULTS/containers_final.txt"
      else
        echo "$n PRESENT_OR_UNKNOWN" >> "$RESULTS/containers_final.txt"; ok=0
      fi
    done
    rp_verify_cleanup launcher || ok=0
    ro_t "$ce" 10 python3 -I "$PK/box/idle_guard.py" stop "$RESULTS" >> "$RESULTS/idle_guard.log" 2>&1 || true
  fi
  ro_sweep main "$ce"                       # R6: every host process this launcher started, killed and verified gone
  (( SESS_OK )) || ok=0
  if (( ok )); then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; [[ -n "${RESULTS:-}" ]] && rm -f "$RESULTS/.cleanup_done"; fi
  if (( CLEANUP_VERIFIED )) && declare -F stop_watchdog > /dev/null; then   # disarmed only after a verified cleanup
    stop_watchdog
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do same_proc "${WD_PID:-}" "${WD_START:-}" || break; sleep 0.2; done
    if same_proc "${WD_PID:-}" "${WD_START:-}"; then CLEANUP_VERIFIED=0; WD_FINAL="RUNNING after its stop"; else WD_FINAL=stopped; fi
  else
    WD_FINAL="left armed: the cleanup is not verified"
  fi
  [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]] || return 0
  echo "$WD_FINAL" > "$RESULTS/watchdog_final.txt"
  echo "$CLEANUP_VERIFIED" > "$RESULTS/cleanup_verified.txt"
  while IFS= read -r i; do echo "$i"; done < "$RO_SESS_FILE" > "$RESULTS/host_sessions.txt" 2>/dev/null
  c=$(( HARD_END - 16 ))
  ro_t "$c" 25 python3 -I "$PK/box/ro_summary.py" --results "$RESULTS" > "$RESULTS/summary.log" 2>&1
  echo $? > "$RESULTS/summary.rc"
  ro_t "$c" 5 tail -3 "$RESULTS/summary.log" 2>/dev/null
  echo "$RO_LATE_SIGNAL" > "$RESULTS/late_signal.txt"
  ro_sweep final "$c"                       # the summary's own session (and anything after the main sweep)
  (( SESS_OK )) || { CLEANUP_VERIFIED=0; echo 0 > "$RESULTS/cleanup_verified.txt"; }
  return 0
}
