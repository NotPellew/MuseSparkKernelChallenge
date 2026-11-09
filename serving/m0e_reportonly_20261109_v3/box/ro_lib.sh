# shellcheck shell=bash
# M0e REPORT-ONLY job for patch 8c74d628 (serving/m0e_reportonly_20261109_v3, PREREG.md): the launcher's steps. Sourced by
# box/run_ro.sh after the pinned rp_lib.sh (rp_now, proc_start, same_proc, signal_bound, watchdog). tests/test_ro_lib.py drives
# every function here with stub commands (docker, python3, nvidia-smi, ...) and a fake clock (rp_now). No VM, price, okc or
# git action; no verdict: the summary (box/ro_summary.py) is COMPLETE / INCOMPLETE plus findings.
#
# v3 (Sol's re-check of v2, FIX FIRST): three structural rules replace v2's case-by-case fixes.
#   D  ONE ABSOLUTE END per phase. The job has HARD_END; each step has its end, computed once when the step starts; the
#      cleanup has fixed absolute phase ends counted back from HARD_END (CL_PRE_END, CL_SWEEP_END, CL_SUM_END, CL_JOB_END).
#      Every command, kill, wait and poll takes the remaining time to ITS phase end (ro_t / ro_docker / ro_nap clip to it,
#      and refuse with rc 124 when less than 1 s is left). There is no fallback with its own timeout: a host kill is the
#      shell's builtin `kill` (no process is started for it), and the host sweep only waits, bounded by its end.
#   C  CONTAINER-LEVEL CONTAINMENT. Each report-only step is ONE container, `docker run -d --rm --init --name NAME`, running
#      a pinned in-container script (box/ro_step_*.sh) that derives every inner timeout from the one end it is given. The
#      host only starts it, polls `docker ps -a`, and at the step's end `docker kill`s it and polls until the daemon says it
#      is gone. The summary also runs in its own container (`docker run --rm --init`, the host user, no network), so
#      nothing it starts can outlive it. A host sweep remains ONLY for what runs on the host (the setup commands, the
#      tree build, the fetcher, the idle guard's refresher, the docker CLI calls), each in its own recorded session.
#   P  PUBLICATION LAST. The cleanup verifies (containers, scratch, the host sweep), then runs the summary (it writes only
#      report.provisional.*), then checks the summary container is gone, then disarms the watchdog and checks it ended,
#      and only then publishes report.json / REPORT_ONLY.md and .cleanup_done. Any failure on the way publishes an
#      INCOMPLETE report written by shell builtins with the reason, never creates .cleanup_done, and leaves the
#      watchdog armed (exit 6).
# Kept from v1 / v2: R2 the cleanup is reserved first (RO_FINAL_RESERVE); the companion's minimum window is reserved before
# the decode step; R3 a step that cannot fit is not started; R4 only this job's own scratch, tree and containers are
# deleted, by recorded name; R5 a TERM / INT goes straight to the cleanup (every host command is waited for in the
# background); R6 every host child in its own recorded session.
#
# Caps (s). Bases: MEASURED in the main job's results (PREREG.md section 8 cites them); the GPU file 5-7 min cold (CLAIMED).
RO_FINAL_RESERVE=290     # the cleanup at every cap takes at most 137 s (CL_* below; tests/test_ro_lib.py Z1 measures it): >= 2.1x
CL_JOB_TAIL=20           # CL_JOB_END = HARD_END - 20 (rp_lib's watchdog acts at HARD_END - 15)
CL_WD=6                  # the watchdog's disarm and its check (3), the session record's removal (3): CL_SUM_END .. CL_JOB_END
CL_SUM=30                # the summary container: run 20, gone-check 5, kill 5: CL_SWEEP_END .. CL_SUM_END
CL_SWEEP=10              # the host sweep's wait: CL_PRE_END .. CL_SWEEP_END
RO_SETUP_CAP=150         # the whole setup: expected 20-60 s
RO_GRACE=3               # a step container may outlive its work end by this before the host kills it
RO_DEC_CTR=30 RO_DEC_RUN_CAP=240 RO_DEC_RUN_MIN=90 RO_DEC_TEARDOWN=40   # teardown: grace 3, kill 8, gone 8, fetcher 5, scratch 15
RO_DEC_WINDOW=$(( RO_DEC_CTR + 30 + RO_DEC_RUN_CAP + 12 + RO_DEC_TEARDOWN ))   # 352: container, two checks, probe, its margins
RO_COMP_CTR=30 RO_COMP_PROBE=20 RO_COMP_CPU_CAP=120 RO_COMP_CPU_MIN=20 RO_COMP_GPU_CAP=600 RO_COMP_GPU_MIN=300 RO_COMP_TEARDOWN=20
RO_COMP_MIN_WINDOW=$(( RO_COMP_CTR + RO_COMP_PROBE + 60 + RO_COMP_GPU_MIN + RO_COMP_TEARDOWN ))  # 430: reserved before decode
RO_CHILD=""
RO_IN_CLEANUP=0
RO_LATE_SIGNAL=0
DEC_NAME=""
COMP_NAME=""
SUM_NAME=""
FETCH_SUB_PID=""
FETCH_SUB_START=""
SESS_OK=0
RO_EARLY=""
RO_KILLED=""

ro_log() { echo "[ro] $(date -u +%H:%M:%S) $*"; }
ro_left() { echo $(( $1 - $(rp_now) )); }   # END -> seconds left (may be negative)
ro_readf() { local x; { read -r x < "$1"; } 2>/dev/null && echo "$x" || echo none; }   # FILE: its first line or "none" (builtin)
ro_copyf() { local l; { while IFS= read -r l || [[ -n "$l" ]]; do printf '%s\n' "$l"; done < "$1"; } > "$2" 2>/dev/null; }   # builtins

# ------------------------------------------------------------------------------------------ host sessions (R6) and rule D
ro_sess_rec() {  # PID LABEL: record a session this launcher started (leader pid = session id; its start time, or -)
  local st
  st="$(proc_start "$1")"
  printf '%s %s %s\n' "$1" "${st:--}" "$2" >> "$RO_SESS_FILE" 2>/dev/null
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

ro_sess_kill() {  # SID: the builtin KILL to every live process of session SID (no process is started, nothing to time out)
  local p
  for p in $(ro_sess_live "$1"); do kill -KILL "$p" 2>/dev/null; done
}

ro_t() {  # END CAP CMD...: a host command in its own recorded session, KILL timeout min(CAP, END - now - 1), waited for in the
  # background (R5); stdout / stderr are the caller's; rc 124 unrun if less than 1 s is left before END (rule D)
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

ro_docker() {  # END CAP ARGS...: one docker CLI call, clipped to END. With a sudo docker the timeout runs INSIDE sudo (as
  # root), so it can end the root-owned client; ro_t's own timeout bounds the whole call either way.
  local end="$1" cap="$2" c
  shift 2
  if [[ "${DOCKER[0]}" == sudo ]]; then
    c=$(( end - $(rp_now) - 1 ))
    (( c > cap )) && c=$cap
    (( c >= 1 )) || return 124
    ro_t "$end" "$cap" sudo -n timeout --signal=KILL "$c" docker "$@"
  else
    ro_t "$end" "$cap" docker "$@"
  fi
}

ro_nap() { ro_t "$1" "$2" sleep "$2"; }   # END N: wait N s, never past END

ro_ctr_state() {  # NAME END: "absent", "present" or "unknown" (the daemon asked once, clipped to END)
  local out
  if out="$(ro_docker "$2" 5 ps -a -q --filter "name=^${1}\$" 2>/dev/null)"; then
    [[ -z "$out" ]] && echo absent || echo present
  else
    echo unknown
  fi
}

ro_ctr_end() {  # NAME UNTIL END: let the container run until UNTIL (poll every 2 s); if it is still there then, docker
  # kill it and poll until the daemon says it is gone, all by END. Prints the final state (absent / present / unknown).
  local n="$1" until="$2" end="$3" st
  st="$(ro_ctr_state "$n" "$end")"
  while [[ "$st" != absent ]] && (( $(ro_left "$until") >= 3 )); do
    ro_nap "$until" 2
    st="$(ro_ctr_state "$n" "$end")"
  done
  if [[ "$st" != absent ]]; then
    RO_KILLED="$n"
    ro_docker "$end" 8 kill "$n" > /dev/null 2>&1
    st="$(ro_ctr_state "$n" "$end")"
    while [[ "$st" != absent ]] && (( $(ro_left "$end") >= 3 )); do
      ro_nap "$end" 1
      st="$(ro_ctr_state "$n" "$end")"
    done
  fi
  echo "$st"
}

ro_sweep() {  # LABEL END: every recorded host session: the builtin KILL to its live processes, then wait (bounded by END
  # only) until every session is empty. A session reached at or after END is NOT swept. Writes RESULTS/host_sessions_LABEL.txt
  # (first line: totals) when RESULTS exists; SESS_OK=1 only if every recorded session was swept and is empty.
  local label="$1" end="$2" sid st lb n m=0 k=0 still=0 notswept=0 total=0 body="" left ledger=""
  local -a killed=()
  SESS_OK=1
  if [[ ! -f "${RO_SESS_FILE:-}" ]]; then SESS_OK=0; body="no session record"$'\n'; total=0
  else
    while read -r sid st lb; do
      [[ "$sid" =~ ^[0-9]+$ ]] || continue
      total=$(( total + 1 ))
      ledger+="$sid $st $lb"$'\n'      # the ledger this sweep covered: exactly these sessions
      if (( $(ro_left "$end") < 1 )); then notswept=$(( notswept + 1 )); body+="$sid $lb result=not_swept"$'\n'; continue; fi
      if [[ "$st" =~ ^[0-9]+$ && -e "/proc/$sid" ]] && ! same_proc "$sid" "$st"; then body+="$sid $lb reused=skipped"$'\n'; continue; fi
      left="$(ro_sess_live "$sid")"
      [[ -z "$left" ]] && continue
      set -- $left
      killed+=("$sid:$#:$lb")
      ro_sess_kill "$sid"
    done < "$RO_SESS_FILE"
    for n in "${killed[@]}"; do   # one shared wait, bounded by END (rule D), then each session's verdict
      sid="${n%%:*}"
      while [[ -n "$(ro_sess_live "$sid")" ]] && (( $(ro_left "$end") >= 2 )); do ro_nap "$end" 1; done
      left="$(ro_sess_live "$sid")"
      lb="${n##*:}"; n="${n#*:}"; n="${n%%:*}"
      m=$(( m + 1 )); k=$(( k + n ))
      if [[ -n "$left" ]]; then SESS_OK=0; still=$(( still + 1 )); body+="$sid $lb killed=$n result=still_running pids=$(echo $left)"$'\n'
      else body+="$sid $lb killed=$n result=gone"$'\n'; fi
    done
  fi
  (( notswept )) && SESS_OK=0
  if [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]]; then
    printf '%s' "$ledger" > "$RESULTS/host_sessions.txt"
    printf 'sessions=%s live=%s killed=%s still_running=%s not_swept=%s ok=%s\n%s%s' "$total" "$m" "$k" "$still" "$notswept" "$SESS_OK" \
      "$RO_EARLY" "$body" > "$RESULTS/host_sessions_$label.txt"
  fi
  return 0
}

ro_outcome() { printf '%s\n' "$2" > "$1/outcome.txt"; ro_log "$(basename "$1"): $2"; }

ro_env() { printf '%s=%s\n' "$1" "$2" >> "$RESULTS/batch_env.txt"; }

# ------------------------------------------------------------------------------------------ setup (one deadline: SETUP_END)
ro_tree() {  # the patched tree + the companion's test files, by box/ro_tree.sh under one KILL timeout (its process group)
  local d="$RESULTS/00_setup" rc t0
  t0=$(rp_now)
  ro_bg "$SETUP_END" 120 "$d/tree.log" bash "$PK/box/ro_tree.sh" "$TREE" "$d"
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

ro_fetch_stop() {  # END: TERM the fetcher (identity-bound), wait up to 5 s by END, then the builtin KILL to its whole session
  local end="$1" pid="" st="" lim
  { read -r pid st < "$RESULTS/fetch/fetcher.pid"; } 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  signal_bound TERM "$FETCH_SUB_PID" "$FETCH_SUB_START"
  lim=$(( $(rp_now) + 5 )); (( lim > end )) && lim=$end
  while { same_proc "$pid" "$st" || same_proc "$FETCH_SUB_PID" "$FETCH_SUB_START"; } && (( $(ro_left "$lim") >= 2 )); do ro_nap "$lim" 1; done
  signal_bound KILL "$pid" "$st"
  [[ -n "$FETCH_SUB_PID" ]] && ro_sess_kill "$FETCH_SUB_PID"
  if same_proc "$pid" "$st" || same_proc "$FETCH_SUB_PID" "$FETCH_SUB_START"; then echo running > "$RESULTS/fetch/stopped.txt"
  else echo stopped > "$RESULTS/fetch/stopped.txt"; fi
}

ro_scratch_remove() {  # END: the weight scratch this job created (R4), host side (the containers mount it read only)
  local end="$1"
  [[ -n "${SCRATCH:-}" ]] || return 0
  [[ -e "$SCRATCH" ]] && ro_t "$end" 15 rm -rf "$SCRATCH" 2>/dev/null
  if [[ -e "$SCRATCH" ]]; then echo "scratch_removed=NO ($SCRATCH)" > "$RESULTS/scratch_removed.txt"
  else echo "scratch_removed=yes" > "$RESULTS/scratch_removed.txt"; fi
}

# ------------------------------------------------------------------------------------------ 10_decode: ONE container (rule C)
ro_decode() {
  local d="$RESULTS/10_decode" end work rc lim st
  end=$(( $(rp_now) + RO_DEC_WINDOW ))
  lim=$(( CLEAN_AT - RO_COMP_MIN_WINDOW ))            # R2: the companion's minimum window is reserved first
  (( end > lim )) && end=$lim
  work=$(( end - RO_DEC_TEARDOWN ))                   # the step's one end (rule D); its teardown is reserved after it
  ro_t "$work" 5 mkdir -p "$d/run" || { ro_log "decode: could not create $d"; return 0; }
  echo "start_epoch=$(rp_now) end_epoch=$end work_end_epoch=$work" > "$d/window.txt"
  if (( $(ro_left "$work") < RO_DEC_CTR + RO_DEC_RUN_MIN + 42 )); then
    ro_outcome "$d" "not run: $(ro_left "$work") s left in the decode window (needs $(( RO_DEC_CTR + RO_DEC_RUN_MIN + 42 )) s)"
    return 0
  fi
  DEC_NAME="m0e_ro_dec_$$_$(rp_now)"
  CNAME="$DEC_NAME"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  ro_env container_decode "$CNAME"
  echo "$CNAME" > "$d/container_name.txt"
  # Mounts: this packet and the pinned realprobe directory (read only; NOT the repo), this step's record dir, the fetch
  # state (read only), the tree, the scratch. The container IS the step: --rm --init, killed by name at its end.
  ro_docker "$work" "$RO_DEC_CTR" run -d --rm --init --name "$CNAME" --gpus all --ipc=host \
    -v "$REPO/$PK:$REPO/$PK:ro" -v "$REPO/$RPB:$REPO/$RPB:ro" -v "$RESULTS/10_decode:$RESULTS/10_decode" \
    -v "$RESULTS/fetch:$RESULTS/fetch:ro" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO/$PK" \
    -e PYTHONPATH="$TREE/python" -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR=/tmp/m0e_ro_decode_ext \
    -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" "$IMAGE" \
    bash "$REPO/$PK/box/ro_step_decode.sh" "$d" "$work" "$(id -u):$(id -g)" "$REPO/$PK" "$RO_DEC_RUN_CAP" "$RO_DEC_RUN_MIN" \
    > "$d/container_id.txt" 2> "$d/container_run.err"
  rc=$?
  echo "$rc" > "$d/container_run.rc"
  RO_KILLED=""
  ro_ctr_end "$CNAME" $(( work + RO_GRACE )) $(( work + RO_GRACE + 16 )) > "$d/container_final.txt"
  st="$(ro_readf "$d/container_final.txt")"
  [[ -n "$RO_KILLED" ]] && echo "killed at its work end + ${RO_GRACE} s" > "$d/container_killed.txt"
  if (( rc != 0 )); then ro_outcome "$d" "not run: the decode container did not start (rc $rc)"
  elif [[ -f "$d/step_outcome.txt" ]]; then ro_outcome "$d" "$(ro_readf "$d/step_outcome.txt")"
  else ro_outcome "$d" "cut: the decode container did not finish by its work end and was killed (no step outcome)"; fi
  ro_fetch_stop "$end"
  ro_scratch_remove "$end"
  return 0
}

# ------------------------------------------------------------------------------------------ 20_companion: ONE container
ro_companion() {
  local d="$RESULTS/20_companion" end work rc left st
  ro_t "$CLEAN_AT" 5 mkdir -p "$d" || { ro_log "companion: could not create $d"; return 0; }
  end=$CLEAN_AT                                       # R2: the final reserve begins here
  work=$(( end - RO_COMP_TEARDOWN ))                  # the step's one end (rule D)
  echo "start_epoch=$(rp_now) end_epoch=$end work_end_epoch=$work" > "$d/window.txt"
  if [[ -n "$DEC_NAME" && "$(ro_readf "$RESULTS/10_decode/container_final.txt")" != absent ]]; then
    ro_outcome "$d" "not run: the decode container $DEC_NAME is not confirmed removed (the GPU may still be held)"; return 0
  fi
  if [[ "$(ro_readf "$RESULTS/00_setup/tree.rc")" != 0 ]]; then ro_outcome "$d" "not run: the tree was not built and verified"; return 0; fi
  left=$(ro_left "$work")
  if (( left < RO_COMP_CTR + RO_COMP_PROBE + RO_COMP_GPU_MIN + 18 )); then
    ro_outcome "$d" "not run: ${left} s left in the companion window (needs $(( RO_COMP_CTR + RO_COMP_PROBE + RO_COMP_GPU_MIN + 18 )) s)"
    return 0
  fi
  COMP_NAME="m0e_ro_comp_$$_$(rp_now)"
  CNAME="$COMP_NAME"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  ro_env container_companion "$CNAME"
  echo "$CNAME" > "$d/container_name.txt"
  ro_docker "$work" "$RO_COMP_CTR" run -d --rm --init --name "$CNAME" --gpus all --ipc=host \
    -v "$TREE:$TREE:ro" -v "$REPO/$PK/box:$REPO/$PK/box:ro" -v "$d:$d" -w "$TREE" -e PYTHONPATH="$TREE/python" \
    -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_EXTENSIONS_DIR=/tmp/m0e_ro_companion_ext "$IMAGE" \
    bash "$REPO/$PK/box/ro_step_companion.sh" "$d" "$work" "$(id -u):$(id -g)" "$RO_COMP_CPU_CAP" "$RO_COMP_CPU_MIN" \
    "$RO_COMP_GPU_CAP" "$RO_COMP_GPU_MIN" > "$d/container_id.txt" 2> "$d/container_run.err"
  rc=$?
  echo "$rc" > "$d/container_run.rc"
  RO_KILLED=""
  ro_ctr_end "$CNAME" $(( work + RO_GRACE )) "$end" > "$d/container_final.txt"
  st="$(ro_readf "$d/container_final.txt")"
  [[ -n "$RO_KILLED" ]] && echo "killed at its work end + ${RO_GRACE} s" > "$d/container_killed.txt"
  if (( rc != 0 )); then ro_outcome "$d" "not run: the companion container did not start (rc $rc)"
  elif [[ -f "$d/step_outcome.txt" ]]; then ro_outcome "$d" "$(ro_readf "$d/step_outcome.txt")"
  else ro_outcome "$d" "cut: the companion container did not finish by its work end and was killed (no step outcome)"; fi
  return 0
}

# ------------------------------------------------------------------------------------------ cleanup (reserved first; rule P)
# Absolute phase ends, counted back from HARD_END (rule D): PRE (containers, fetcher, scratch, ownership, tree, receipt, idle
# guard) by CL_PRE_END; the host sweep by CL_SWEEP_END; the summary container by CL_SUM_END; the watchdog's disarm by
# CL_JOB_END. Caps at worst (the PRE phase, its commands in order): fetcher 5, a live container (state 5, kill 8, gone 8)
# 21 + the other container's state 5, find 5 + sudo chown 10, scratch 15, tree 10, the final container states 2 x 5, idle
# guard stop 10 = 91; the sweep 10; the summary 30; the watchdog 3 and the session record 3: 137 s, inside the 290-s reserve
# (2.12x; tests/test_ro_lib.py Z1 measures it with every cleanup command at its cap).
CLEANUP_VERIFIED=0
PUBLISHED=""
ro_bash_report() {  # REASON: the INCOMPLETE report, written by shell builtins only (no process can fail or linger)
  printf '{"report_only": true, "verdict": null, "status": "INCOMPLETE", "published_by": "launcher (withheld the summary)", "findings": ["%s"]}\n' \
    "${1//\"/\'}" > "$RESULTS/report.json" 2>/dev/null
  printf '# M0e REPORT-ONLY job: INCOMPLETE (the launcher withheld the summary)\n\n- %s\n' "$1" > "$RESULTS/REPORT_ONLY.md" 2>/dev/null
}

ro_cleanup() {
  local n ok=1 ctr_ok=1 why="" st i
  local je=$(( HARD_END - CL_JOB_TAIL ))
  local se=$(( je - CL_WD )) we=$(( je - CL_WD - CL_SUM ))
  local pe=$(( we - CL_SWEEP ))
  RO_IN_CLEANUP=1
  trap 'RO_LATE_SIGNAL=1' INT TERM
  trap - EXIT
  if [[ -n "$RO_CHILD" ]]; then   # the running host command's WHOLE session, at once, by the builtin kill (R6)
    set -- $(ro_sess_live "$RO_CHILD")
    ro_sess_kill "$RO_CHILD"
    RO_EARLY="$RO_CHILD early_kill killed=$#"$'\n'
    RO_CHILD=""
  fi
  if [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]]; then
    date -u +%Y-%m-%dT%H:%M:%SZ > "$RESULTS/cleanup_started_utc.txt"
    echo "pre_end=$pe sweep_end=$we summary_end=$se job_end=$je" > "$RESULTS/cleanup_window.txt"
    ro_fetch_stop "$pe"
    for n in "$DEC_NAME" "$COMP_NAME"; do   # each step container ever started: killed if still there, then asked again;
      [[ -n "$n" ]] || continue             # each gets its OWN end, computed once (state 5 + kill 8 + gone 8 = 21 s), never past pe
      i=$(( $(rp_now) + 21 )); (( i > pe )) && i=$pe
      st="$(ro_ctr_end "$n" "$(rp_now)" "$i")"
    done
    if [[ -n "$(ro_t "$pe" 5 find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
      ro_t "$pe" 10 sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null
    fi
    ro_scratch_remove "$pe"
    if [[ -n "${TREE:-}" && -e "${TREE:-}" ]]; then
      ro_t "$pe" 10 rm -rf "$TREE" 2>/dev/null
      [[ -e "$TREE" ]] && echo "left: $TREE" > "$RESULTS/tree_removed.txt" || echo removed > "$RESULTS/tree_removed.txt"
    fi
    : > "$RESULTS/containers_final.txt"
    for n in "$DEC_NAME" "$COMP_NAME"; do
      [[ -n "$n" ]] || continue
      st="$(ro_ctr_state "$n" "$pe")"
      echo "$n $([[ $st == absent ]] && echo absent || echo PRESENT_OR_UNKNOWN)" >> "$RESULTS/containers_final.txt"
      [[ "$st" == absent ]] || { ok=0; ctr_ok=0; why+="container $n is $st; "; }
    done
    [[ -n "${SCRATCH:-}" && -e "${SCRATCH:-}" ]] && { ok=0; why+="the weight scratch is still there; "; }
    n=""; [[ -n "$COMP_NAME" ]] && n="$COMP_NAME" || n="$DEC_NAME"
    printf '{"verified": %s, "by": "launcher", "container": "%s", "container_absent": %s, "scratch": "%s", "scratch_absent": %s, "checked_utc": "%s"}\n' \
      "$([[ $ok == 1 ]] && echo true || echo false)" "$n" "$([[ $ctr_ok == 1 ]] && echo true || echo false)" \
      "${SCRATCH:-}" "$([[ -z "${SCRATCH:-}" || ! -e "${SCRATCH:-}" ]] && echo true || echo false)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      > "$RESULTS/cleanup_receipt.json"
    ro_t "$pe" 10 python3 -I "$PK/box/idle_guard.py" stop "$RESULTS" >> "$RESULTS/idle_guard.log" 2>&1
  fi
  ro_sweep final "$we"                     # rule C: only host processes remain to sweep; rule D: bounded by its end
  (( SESS_OK )) || { ok=0; why+="a host process of this job is still running, or a session was not swept (host_sessions_final.txt); "; }
  [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]] || { CLEANUP_VERIFIED=$ok; ro_disarm "$ok" "$je"; return 0; }
  echo "$ok" > "$RESULTS/cleanup_verified.txt"
  echo "$RO_LATE_SIGNAL" > "$RESULTS/late_signal.txt"
  # Only a verified cleanup goes on to the summary (otherwise the launcher publishes its own INCOMPLETE report, and the
  # watchdog stays armed on the step container it names; the full summary can be run on the PC from the fetched records).
  (( ok )) || { ro_disarm 0 "$je" "$why"; return 0; }
  # the summary in its own container (rule C), as the host user, no network; it writes only report.provisional.*
  SUM_NAME="m0e_ro_sum_$$_$(rp_now)"
  CNAME="$SUM_NAME"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  ro_env container_summary "$SUM_NAME"
  ro_docker "$se" 20 run --rm --init --name "$SUM_NAME" --user "$(id -u):$(id -g)" --network none \
    -v "$REPO/$PK:$REPO/$PK:ro" -v "$RESULTS:$RESULTS" "$IMAGE" python3 -I "$REPO/$PK/box/ro_summary.py" --results "$RESULTS" \
    --provisional > "$RESULTS/summary.log" 2>&1
  echo $? > "$RESULTS/summary.rc"
  st="$(ro_ctr_end "$SUM_NAME" "$(rp_now)" "$se")"
  echo "$st" > "$RESULTS/summary_container_final.txt"
  [[ "$st" == absent ]] || { ok=0; why+="the summary container is $st; "; }
  [[ -s "$RESULTS/report.provisional.json" && -s "$RESULTS/REPORT_ONLY.provisional.md" ]] || { ok=0; why+="the summary left no provisional report; "; }
  [[ "$(ro_readf "$RESULTS/summary.rc")" =~ ^(0|3)$ ]] || { ok=0; why+="the summary exited $(ro_readf "$RESULTS/summary.rc"); "; }
  ro_disarm "$ok" "$je" "$why"
  return 0
}

ro_disarm() {  # OK JOB_END [WHY]: rule P. Only if everything was verified: disarm the watchdog, check it ended, publish.
  local ok="$1" je="$2" why="${3:-}"
  if (( ok )) && declare -F stop_watchdog > /dev/null; then
    stop_watchdog
    while same_proc "${WD_PID:-}" "${WD_START:-}" && (( $(ro_left $(( je - 3 ))) >= 2 )); do   # rule D: by CL_JOB_END - 3
      ro_nap $(( je - 3 )) 1
    done
    if same_proc "${WD_PID:-}" "${WD_START:-}"; then ok=0; WD_FINAL="RUNNING after its stop"; why+="the watchdog did not end after its stop; "
    else WD_FINAL=stopped; fi
  else
    WD_FINAL="left armed: the cleanup is not verified"
  fi
  CLEANUP_VERIFIED=$ok
  [[ -n "${RESULTS:-}" && -d "${RESULTS:-}" ]] || return 0
  echo "$WD_FINAL" > "$RESULTS/watchdog_final.txt"
  echo "$ok" > "$RESULTS/cleanup_verified.txt"
  if (( ok )); then
    ro_copyf "$RESULTS/report.provisional.json" "$RESULTS/report.json"
    ro_copyf "$RESULTS/REPORT_ONLY.provisional.md" "$RESULTS/REPORT_ONLY.md"
    echo published > "$RESULTS/publication.txt"
    : > "$RESULTS/.cleanup_done"
    PUBLISHED="$(ro_readf "$RESULTS/summary.rc")"
  else
    echo "withheld: $why" > "$RESULTS/publication.txt"
    ro_bash_report "cleanup NOT verified; the summary was withheld: $why"
    PUBLISHED=withheld
  fi
  ro_log "publication: $(ro_readf "$RESULTS/publication.txt")"
}
