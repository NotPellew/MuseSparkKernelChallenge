stop_fetcher() {
  local pid="" st="" n
  read -r pid st < "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  n="$(clip 30)"
  for _ in $(seq 1 "$n"); do same_proc "$pid" "$st" || break; sleep 1; done
  signal_bound KILL "$pid" "$st"
  same_proc "$pid" "$st" || rm -f "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
}
cleanup() {  # idempotent, each step clipped to HARD_END: scratch first, both containers removed by name, then rp_verify_cleanup
  trap - EXIT
  stop_fetcher
  [[ -n "${NVML_PID:-}" ]] && signal_bound TERM "$NVML_PID" "$NVML_START"
  local c n
  for n in "$C2B" "$CNAME"; do   # root-owned files under SCRATCH are removed from inside the containers first
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$n" rm -rf "$S2B" >/dev/null 2>&1 || true
  done
  if [[ -n "${SCRATCH:-}" && -d "${SCRATCH:-}" ]]; then
    du -sb "$SCRATCH" 2>/dev/null | awk '{print "scratch_bytes_before_delete=" $1}' > "$RESULTS/scratch_removed.txt" || true
    c="$(clip 40)"; (( c > 0 )) && { timeout --signal=KILL "$c" rm -rf "$SCRATCH" 2>/dev/null || timeout --signal=KILL "$(clip 10)" sudo -n rm -rf "$SCRATCH" 2>/dev/null || true; }
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO ($SCRATCH)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes" >> "$RESULTS/scratch_removed.txt"
  fi
  for n in "$C2B" "$CNAME"; do
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$n" chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$n" >/dev/null 2>&1 || true
  done
  if [[ -n "$(find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
    c="$(clip 15)"; (( c > 0 )) && timeout --signal=KILL "$c" sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
  fi
  [[ -n "${TREE:-}" ]] && timeout --signal=KILL "$(( $(clip 10) > 0 ? $(clip 10) : 1 ))" rm -rf "$TREE" 2>/dev/null || true
  # rp_verify_cleanup asks the daemon about CNAME (the stage 3 container, or the stage 2b one if stage 3 never ran);
  # the stage 2b container's absence is asked here too and recorded beside the receipt.
  c="$(clip 10)"
  if (( c > 0 )) && [[ -z "$(timeout --signal=KILL "$c" "${DOCKER[@]}" ps -a -q --filter "name=^${C2B}\$" 2>/dev/null)" ]]; then
    echo "absent" > "$RESULTS/02b_tiny/container_final.txt"
  else
    echo "PRESENT_OR_UNKNOWN" > "$RESULTS/02b_tiny/container_final.txt"
  fi
  if rp_verify_cleanup launcher && [[ "$(cat "$RESULTS/02b_tiny/container_final.txt")" == absent ]]; then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; fi
  # stop refreshing the idle flag; it stays fresh for the session's fetch, which hands it back before the stop; a detached
  # delayed release hands it back anyway if the VM is still up 15 min later
  bash "$M0E/box/idle_guard.sh" stop "$RESULTS" > /dev/null 2>&1 || true
  setsid nohup bash "$REPO/$M0E/box/idle_guard.sh" release 900 > /dev/null 2>&1 < /dev/null &
  return 0
}
c2b() { local s; s="$(clip "$1" "$T2B_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"; }
c2a() { local s; s="$(clip "$1" "$T2B_ARMS_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"; }
s2b_setup() {
  local rc
  echo "[m0e] stage 2b: setup $(date -u +%H:%M:%S)"
  c2a "$S2B_SNAP" python3 -I "$M0E/box/stage2b_handoff.py" snapshot --out "$D2B/host_before.json" --docker "${DOCKER[*]}" --container "$C2B" \
    --scratch "$S2B" > /dev/null 2>&1 || true
  md5sum "$TINYT/make_tiny.py" "$TINYT/st_io.py" "$TINYT/verify_tiny.py" "$TINYT/launch_tiny.sh" "$TINYT/client.py" > "$D2B/tools_md5.txt"
  set +e
  c2a "$S2B_RUN" "${DOCKER[@]}" run -d --pull=never --name "$C2B" --gpus all --ipc=host --ulimit memlock=-1 \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$S2B:$S2B" -w "$REPO" \
    "$IMAGE" sleep infinity > "$D2B/container_id.txt" 2> "$D2B/container_run.err"
  rc=$?; echo "$rc" > "$D2B/container_run.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_PROBE" "${X2B[@]}" env -u PYTHONPATH python3 -c "import os, sglang; print(os.path.dirname(os.path.realpath(sglang.__file__)))" \
    > "$D2B/image_pkg.txt" 2> "$D2B/image_pkg.err"
  rc=$?; echo "$rc" > "$D2B/image_pkg.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_MAKE" "${X2B[@]}" python3 "$TINYT/make_tiny.py" --out "$S2B/tiny" > "$D2B/make_tiny.log" 2>&1
  rc=$?; echo "$rc" > "$D2B/make_tiny.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_VERIFY" "${X2B[@]}" python3 "$TINYT/verify_tiny.py" "$S2B/tiny" > "$D2B/verify_tiny.log" 2>&1
  rc=$?; echo "$rc" > "$D2B/verify_tiny.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_MD5" "${X2B[@]}" bash -c "cd '$S2B/tiny' && md5sum *" > "$D2B/tiny_md5_before.txt" 2>&1
  rc=$?; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_OVERLAY" "${X2B[@]}" python3 -I "$M0E/box/make_overlay_m0e.py" --patch "$REPO/$M0E/patch.diff" --out "$S2B/overlay" \
    --expect-tree "$TREE/python" --record "$D2B/overlay.json" > "$D2B/overlay.log" 2>&1
  rc=$?; echo "$rc" > "$D2B/overlay.rc"; set -e
  ((rc == 0))
}
s2b_arm() {  # ARM: one fresh server and its client runs, inside container 2b (the driver records; the scorer judges)
  local arm="$1" s rc extra=()
  s="$(clip $(( S2B_ARM + S2B_ARM_MARGIN )) $(( T2B_ARMS_END - S2B_GATE )))"
  # the health window is what is left after the fixed client / proof / stop allowances; at least 60 s or the arm is not run
  (( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 )) \
    || { mkdir -p "$D2B/$arm"; echo "not run: no time left before the stage 2b end" > "$D2B/$arm/not_run"; return 1; }
  [[ "$arm" == patched ]] && extra=(--overlay-pkg "$S2B/overlay/python/sglang" --pythonpath "$S2B/overlay/python")
  echo "[m0e] stage 2b: arm $arm, cap ${s}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL "$s" "${X2B[@]}" python3 -u "$M0E/box/stage2b_arm.py" --arm "$arm" --out "$D2B/$arm" --model "$S2B/tiny" \
    --image-pkg "$(cat "$D2B/image_pkg.txt")" --health-s $(( s - S2B_ARM_MARGIN - 2 * S2B_CLIENT - S2B_PROOF - S2B_STOP )) \
    --client-s "$S2B_CLIENT" --stop-s "$S2B_STOP" "${extra[@]}" --launcher "$REH_LAUNCHER" > "$D2B/$arm.driver.log" 2>&1
  rc=$?; set -e
  echo "$rc" > "$D2B/$arm.driver.rc"
  echo "[m0e] stage 2b: arm $arm exit $rc, end $(date -u +%H:%M:%S)"
  return "$rc"
}
s2b_gate_arm() {  # ARM: the scorer's per-arm checks; a failure ends stage 2b (no later arm starts)
  local rc
  set +e
  c2b "$S2B_GATE" python3 -I "$M0E/box/stage2b_score.py" arm --results "$RESULTS" --arm "$1" > "$D2B/$1.gate.log" 2>&1
  rc=$?; set -e
  echo "[m0e] stage 2b: arm $1 gate exit $rc: $(tail -1 "$D2B/$1.gate.log")"
  return "$rc"
}
s2b_skip_rest() {  # ARM that failed: every later arm is recorded as not run
  local a after=0
  for a in $S2B_ARMS; do
    if ((after)); then mkdir -p "$D2B/$a"; echo "not run: arm $1 failed its stage 2b checks" > "$D2B/$a/not_run"; fi
    [[ "$a" == "$1" ]] && after=1
  done
  return 0
}
s2b_teardown() {  # servers, tiny model, overlay and container 2b gone; then the host-side handoff record
  local c
  echo "[m0e] stage 2b: teardown $(date -u +%H:%M:%S)"
  set +e
  c2b "$S2B_TD_MD5" "${X2B[@]}" bash -c "cd '$S2B/tiny' 2>/dev/null && md5sum *" > "$D2B/tiny_md5_after.txt" 2>&1
  c2b "$S2B_TD_RM" "${X2B[@]}" rm -rf "$S2B/tiny" "$S2B/overlay" >/dev/null 2>&1
  c2b "$S2B_TD_DOCKER" "${DOCKER[@]}" rm -f "$C2B" > "$D2B/container_rm.log" 2>&1
  c2b $(( S2B_TD_SCRATCH / 2 )) rm -rf "$S2B" 2>/dev/null
  [[ -e "$S2B" ]] && c2b $(( S2B_TD_SCRATCH / 2 )) sudo -n rm -rf "$S2B" 2>/dev/null
  c2b "$S2B_TD_CHECK" python3 -I "$M0E/box/stage2b_handoff.py" check --out "$D2B/handoff.json" --docker "${DOCKER[*]}" --container "$C2B" \
    --scratch "$S2B" --before "$D2B/host_before.json" > "$D2B/handoff.log" 2>&1
  set -e
  return 0
}
s2b_score_final() {
  local rc
  set +e
  c2b "$S2B_SCORE" python3 -I "$M0E/box/stage2b_score.py" final --results "$RESULTS" > "$D2B/score.log" 2>&1
  rc=$?; set -e
  echo "[m0e] stage 2b scorer exit $rc: $(tail -1 "$D2B/score.log")"
  return "$rc"
}
s3_not_run() {
  mkdir -p "$RESULTS/30_stage3"
  if [[ "${STAGE2B:-FAIL}" != PASS ]]; then
    echo "not run: stage 2b did not pass (02b_tiny/score.json); no weights fetched, no stage 3 container" > "$RESULTS/30_stage3/not_run"
  else
    echo "not run: the stage 3 handoff checks refused (30_stage3/handoff.json)" > "$RESULTS/30_stage3/not_run"
  fi
  echo "[m0e] stage 3: $(cat "$RESULTS/30_stage3/not_run")"
}
s3_handoff_ok() {  # right before stage 3: the stage 2b container, servers and GPU memory are gone (host view, recorded)
  mkdir -p "$RESULTS/30_stage3"
  bounded 60 python3 -I "$M0E/box/stage2b_handoff.py" check --out "$RESULTS/30_stage3/handoff.json" --docker "${DOCKER[*]}" \
    --container "$C2B" --scratch "$S2B" --before "$D2B/host_before.json" --require-clean > "$RESULTS/30_stage3/handoff.log" 2>&1
}
final_cleanup() {
  cleanup
  trap - EXIT INT TERM
  ((CLEANUP_VERIFIED)) && stop_watchdog
  return 0
}
final_verdicts() {
  local src=none vrc
  set +e
  if ((S3_RAN)); then
    bounded 60 python3 -I "$M0E/box/m0e_score.py" final --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
    src=${PIPESTATUS[0]}
  fi
  bounded 30 python3 -I "$M0E/box/verdicts.py" --results "$RESULTS" --stage3-exit "$src" 2>&1 | tee "$RESULTS/verdicts.log"
  vrc=${PIPESTATUS[0]}
  set -e
  date -u
  echo "[m0e] results=$RESULTS job_exit=$vrc cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
  if ((CLEANUP_VERIFIED == 0)); then
    echo "[m0e] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's containers and weight scratch NOW (exit 6)" >&2
    exit 6
  fi
  exit "$vrc"
}
