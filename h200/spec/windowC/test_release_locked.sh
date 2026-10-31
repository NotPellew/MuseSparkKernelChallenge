#!/usr/bin/env bash
# Mock-box test of h200/release_locked.sh (NO box, NO ssh, NO okc): fake ssh / remote_dev / flush / vmctl / batch_watch in a temp dir via the RL_* hooks,
# a COPY of the real queue.txt. Scenarios: valid probe (1400), invalid probe (step-down to 1300), loaded gate fails, preflight failed,
# TERM while a locked job runs (trap restores + cancels + starts the final watcher), unclean restore readback (AFTER_GRP stays held).
#   bash h200/spec/windowC/test_release_locked.sh [S|F]        (default F)      Everything here is a FAKE: it proves the control flow, not the box.
set -uo pipefail
cd "$(dirname "$0")/../../.."
V=${1:-F}; SPEC=h200/batches/windowC_${V}_DATE.spec
T=$(mktemp -d); trap '[[ -n "${KEEP:-}" ]] || rm -rf "$T"; [[ -n "${KEEP:-}" ]] && echo "kept $T"' EXIT
fails=0
chk() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1   [$2]"; fails=$((fails + 1)); fi; }

mk_fakes() {  # mk_fakes DIR : fake commands + state, driven by $DIR/scenario (one word) and $DIR/box.log
  local D=$1; mkdir -p "$D/res"; : > "$D/box.log"; : > "$D/jobs"; : > "$D/cancel.log"; : > "$D/watch.args"
  cat > "$D/vmctl.sh" <<'EOF'
#!/usr/bin/env bash
echo "okc-h200p RUNNING started-today 1.0 h (cap 8 h)"
EOF
  cat > "$D/flush.sh" <<'EOF'
#!/usr/bin/env bash
# fake next_window_flush.sh: every pending queue line becomes #QUEUED with a new id; its end state comes from the scenario
D=$(dirname "$0"); Q=$RL_Q; sc=$(cat "$D/scenario")
n=$(grep -c . "$D/jobs"); prev=""
while IFS= read -r line; do
  ln=${line%%:*}; spec=${line#*:}; IFS='|' read -r label rest <<<"$spec"; plus=""; [[ "$label" == +* ]] && { plus="+"; label=${label#+}; }
  n=$((n + 1)); id=$(printf '09%02d-nw-%s' "$n" "$label")
  st=done
  case "$sc:$label" in
    preflightfail:wc-preflight) st=failed ;;
    probefail:kimi-pc1400-probe) st=failed ;;
    hang:kimi-pc1400-wgs) st=running ;;
  esac
  echo "$id $st" >> "$D/jobs"
  sed -i "${ln}s/^/#QUEUED $id 12:00Z /" "$Q"
done < <(grep -n -vE '^\s*(#|$)' "$Q")
EOF
  cat > "$D/rdev.sh" <<'EOF'
#!/usr/bin/env bash
D=$(dirname "$0")
case "$1" in
  jobs) cat "$D/jobs" ;;
  wait) if [[ "$(cat "$D/scenario")" == hang ]]; then sleep 30; fi; exit 0 ;;
  cancel) echo "$2" >> "$D/cancel.log"; exit 0 ;;
  *) exit 0 ;;
esac
EOF
  cat > "$D/ssh.sh" <<'EOF'
#!/usr/bin/env bash
# fake ssh: args "-o BatchMode=yes -o ConnectTimeout=20 HOST CMD"; the remote script (if any) is on stdin
D=$(dirname "$0"); sc=$(cat "$D/scenario")
cmd="${*: -1}"; body=$(cat 2>/dev/null)
gate() {  # gate SM : the clock_gate.sh output the fake box would give
  local sm=$1
  if [[ "$sc" == gatefail && "$sm" == 1400 ]]; then echo "  loaded: 20 reads, sm 1395-1400 MHz, off: gpu0:sm=1395"; echo "VERDICT: FAIL"; return 3; fi
  echo "  loaded: 20 reads, sm $sm-$sm MHz"; echo "VERDICT: PASS"; return 0
}
if [[ "$cmd" == *"cat ~/MuseSparkKernelChallenge/"* ]]; then
  v=VALID; [[ "$sc" == invalid ]] && v=INVALID
  [[ "$sc" == garbage ]] && { echo "not json"; exit 0; }
  echo "{\"verdict\": \"$v\", \"lock\": 1400, \"failures\": [$([[ $v == INVALID ]] && echo '"ourswgs: power: pooled has 3/130 busy samples >= 700 W"')]}"; exit 0
fi
if [[ "$body" == *"-lgc 1980,1980"* ]]; then
  echo "RESTORE $(date +%s)" >> "$D/box.log"
  if [[ "$sc" == restoredirty ]]; then echo "  loaded: 10 reads, sm 1500-1830 MHz, off: gpu0:reasons=0x4"; echo "VERDICT: FAIL"; exit 3; fi
  echo "  idle: 10 reads, sm 1830-1830 MHz, off: gpu0:sm=1830"; echo "  loaded: 10 reads, sm 1830-1830 MHz, off: gpu0:sm=1830"; echo "VERDICT: FAIL"; exit 3
fi
if [[ "$cmd" == *"bash -s -- "* ]]; then
  sm=$(sed -E 's/.*bash -s -- ([0-9]+) ([0-9]+).*/\1/' <<<"$cmd"); echo "LOCK $sm $(date +%s)" >> "$D/box.log"; gate "$sm"; exit $?
fi
echo "fake ssh: unhandled: $cmd" >&2; exit 1
EOF
  cat > "$D/watch.sh" <<'EOF'
#!/usr/bin/env bash
echo "$*" >> "$(dirname "$0")/watch.args"
EOF
  chmod +x "$D"/*.sh
}

run_scn() {  # run_scn NAME SCENARIO [extra env...] -> runs release_locked against a copy of the queue, state in $T/NAME
  local nm=$1 sc=$2; shift 2; local D=$T/$nm; mk_fakes "$D"; echo "$sc" > "$D/scenario"; cp h200/next_window/queue.txt "$D/q"
  # emulate release_batch's effect: unhold + flush the spec's normal labels (so they are #QUEUED, like after the real release)
  ( source "$SPEC"; for g in "${GRP[@]}"; do for w in $g; do l=${w#+}; sed -i -E "s/^#HOLD ([+]?${l//./\\.}\|)/\1/" "$D/q"; done; done ) 2>/dev/null
  RL_Q=$D/q bash "$D/flush.sh" 2>/dev/null
  echo "$nm: $(grep -c '^#QUEUED 09' "$D/q") fake-queued"
  env RL_Q="$D/q" RL_SSH="$D/ssh.sh" RL_RDEV="$D/rdev.sh" RL_FLUSH="$D/flush.sh" RL_VMCTL="$D/vmctl.sh" RL_WATCH="$D/watch.sh" \
      RL_RESULTS="$D/res" RL_POLL_S=1 RL_MAX_NORMAL_S=20 "$@" bash h200/release_locked.sh "$SPEC" > "$D/out.txt" 2>&1
  echo $? > "$D/rc"
}
state_of() { grep -c -E "^#QUEUED [0-9]+-[^ ]+ [^ ]+ [+]?$2\|" "$T/$1/q"; }
held() { grep -c -E "^#HOLD [+]?$2\|" "$T/$1/q"; }
boxlines() { awk '$1 == "LOCK" {print $1" "$2; next} NF {print $1}' "$T/$1/box.log" | tr '\n' ';'; }

# A. valid probe -> lock stays 1400, the 1400 set runs, 1300 set stays #HOLD, restore, final watcher with every id
run_scn A valid
chk "A rc 0" '[[ $(cat $T/A/rc) == 0 ]]'
chk "A box sequence LOCK 1400 -> RESTORE" '[[ "$(boxlines A)" == "LOCK 1400;RESTORE;" ]]'
chk "A probe + pair queued" '[[ $(state_of A kimi-pc1400-probe) == 1 && $(state_of A kimi-pc1400-wgs) == 1 && $(state_of A kimi-pc1400-stock) == 1 ]]'
chk "A 1300 set stays #HOLD" '[[ $(held A kimi-pc1300-wgs) == 1 && $(held A kimi-pc1300-stock) == 1 && $(held A wc-b-energy-lock1300) == 1 ]]'
chk "A label file says 1400" 'grep -q "LOCK_ACTIVE=1400 LABEL=\"same-clock at 1400\"" $T/A/res/windowC_${V}_DATE/lock_label.txt'
chk "A final watcher got ids of normal + locked groups, with --" 'grep -q -- " -- " $T/A/watch.args && grep -q "kimi-pc1400-stock" $T/A/watch.args && grep -q "wc-preflight" $T/A/watch.args'
chk "A final watcher fetches the locked result dirs" 'grep -q "h200/results/power_cap_1300" $T/A/watch.args && grep -q "h200/results/power_cap_1400" $T/A/watch.args'
chk "A restore readback accepted (flat 1830)" 'grep -q "restore: loaded readback sm 1830-1830" $T/A/res/windowC_${V}_DATE/locked.log'
chk "A no pending line left in the queue" '[[ $(grep -c -v -E "^\s*(#|$)" $T/A/q) == 0 ]]'

# B. invalid probe -> LOCK 1400, probe, LOCK 1300 (re-gate), the 1300 set, RESTORE
run_scn B invalid
chk "B box sequence" '[[ "$(boxlines B)" == "LOCK 1400;LOCK 1300;RESTORE;" ]]'
chk "B 1300 set queued, 1400 set stays #HOLD" '[[ $(state_of B kimi-pc1300-wgs) == 1 && $(held B kimi-pc1400-wgs) == 1 && $(held B kimi-pc1400-stock) == 1 ]]'
chk "B label says same-clock at 1300" 'grep -q "same-clock at 1300" $T/B/res/windowC_${V}_DATE/lock_label.txt'

# C. the loaded gate at 1400 fails -> nothing runs under the lock, clocks restored (trap), probe stays #HOLD, watcher started
run_scn C gatefail
chk "C rc 1 (abort)" '[[ $(cat $T/C/rc) == 1 ]]'
chk "C box sequence LOCK 1400 -> RESTORE (trap)" '[[ "$(boxlines C)" == "LOCK 1400;RESTORE;" ]]'
chk "C probe never queued" '[[ $(held C kimi-pc1400-probe) == 1 ]]'
chk "C final watcher started" '[[ -s $T/C/watch.args ]]'

# D. preflight failed -> the lock is never taken
run_scn D preflightfail
chk "D no box command at all" '[[ ! -s $T/D/box.log ]]'
chk "D aborted and watcher started" '[[ $(cat $T/D/rc) == 1 && -s $T/D/watch.args ]]'

# E. TERM while a locked job runs: trap cancels queued locked jobs, restores, starts the final watcher
D=$T/E; mk_fakes "$D"; echo hang > "$D/scenario"; cp h200/next_window/queue.txt "$D/q"
( source "$SPEC"; for g in "${GRP[@]}"; do for w in $g; do l=${w#+}; sed -i -E "s/^#HOLD ([+]?${l//./\\.}\|)/\1/" "$D/q"; done; done ) 2>/dev/null
RL_Q=$D/q bash "$D/flush.sh" 2>/dev/null
RL_Q="$D/q" RL_SSH="$D/ssh.sh" RL_RDEV="$D/rdev.sh" RL_FLUSH="$D/flush.sh" RL_VMCTL="$D/vmctl.sh" RL_WATCH="$D/watch.sh" RL_RESULTS="$D/res" RL_POLL_S=1 RL_MAX_NORMAL_S=20 RL_NO_PGREP=1 \
  bash h200/release_locked.sh "$SPEC" > "$D/out.txt" 2>&1 &
pid=$!
for i in $(seq 1 40); do grep -q "locked set at 1400" "$D/out.txt" 2>/dev/null && break; sleep 0.5; done
sleep 1.5; kill -TERM "$pid"; wait "$pid"; echo $? > "$D/rc"
chk "E rc 143" '[[ $(cat $T/E/rc) == 143 ]]'
chk "E trap restored the clocks" 'grep -q "^RESTORE" $T/E/box.log'
chk "E queued locked jobs were cancelled" '[[ $(wc -l < $T/E/cancel.log) -ge 1 ]]'
chk "E final watcher started" '[[ -s $T/E/watch.args ]]'
chk "E no pending line left" '[[ $(grep -c -v -E "^\s*(#|$)" $T/E/q) == 0 ]]'

# F. the restore readback is not clean: AFTER_GRP (if any) stays held; the script still ends 0 and says so
run_scn F restoredirty
chk "F says not clean" 'grep -q "loaded readback NOT clean" $T/F/res/windowC_${V}_DATE/locked.log'

# G. the real release_batch watcher (a fake long-lived process with the exact command line) is stopped by the script
D=$T/G; mk_fakes "$D"; echo valid > "$D/scenario"; cp h200/next_window/queue.txt "$D/q"
( source "$SPEC"; for g in "${GRP[@]}"; do for w in $g; do l=${w#+}; sed -i -E "s/^#HOLD ([+]?${l//./\\.}\|)/\1/" "$D/q"; done; done ) 2>/dev/null
RL_Q=$D/q bash "$D/flush.sh" 2>/dev/null
NM=$( source "$SPEC"; echo "$NAME" )
setsid bash -c "exec -a 'bash h200/batch_watch.sh h200/results/$NM,h200/results/x 0901 0902' sleep 120" & sleep 0.5
before=$(pgrep -f "^bash h200/batch_watch\\.sh h200/results/$NM[, ]" | wc -l)
RL_Q="$D/q" RL_SSH="$D/ssh.sh" RL_RDEV="$D/rdev.sh" RL_FLUSH="$D/flush.sh" RL_VMCTL="$D/vmctl.sh" RL_WATCH="$D/watch.sh" RL_RESULTS="$D/res" RL_POLL_S=1 \
  bash h200/release_locked.sh "$SPEC" > "$D/out.txt" 2>&1; echo $? > "$D/rc"
after=$(pgrep -f "^bash h200/batch_watch\\.sh h200/results/$NM[, ]" | wc -l)
chk "G the old watcher existed ($before) and is gone ($after)" '[[ $before -ge 1 && $after == 0 ]]'
pkill -f "h200/batch_watch.sh h200/results/$NM" 2>/dev/null

echo "---"; [[ $fails == 0 ]] && echo "ALL MOCK-BOX TESTS PASSED ($V)" || echo "MOCK-BOX TESTS FAILED: $fails"
exit $((fails != 0))
