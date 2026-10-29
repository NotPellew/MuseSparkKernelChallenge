#!/usr/bin/env bash
# Start / stop / status of the PREEMPTIBLE H200 dev VM through the Nebius CLI, as the dedicated service account
# okc-vm-control (role compute.instance-power-operator, scoped to this one VM; Yannic approved 2026-10-27).
# Every start/stop is logged with UTC time to h200/results/vmctl.log, and today's started hours are summed so the
# orchestrator can respect the daily cap (default 8 h, VMCTL_DAILY_CAP_H). The VM still powers itself off after 20
# idle minutes (h200/h100_cloud_init.yaml) and can be preempted; neither is logged here, so `status` and `start`
# append a 'STOPPED observed' line when the VM is down but the log's last event is a START (the local 15-min timer
# calls status, so a self-stop is over-counted by at most ~15 min).
# usage: bash h200/vmctl.sh status|start|stop [--force]      (config: h200/vmctl.conf, IDs only, no secrets)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CONF="$HERE/vmctl.conf"; LOG="$HERE/results/vmctl.log"
NEBIUS=${NEBIUS:-$HOME/.nebius/bin/nebius}
[[ -f "$CONF" ]] || { echo "vmctl: missing $CONF (VMCTL_INSTANCE_ID, VMCTL_PROFILE)"; exit 2; }
# shellcheck source=/dev/null
source "$CONF"
: "${VMCTL_INSTANCE_ID:?}" "${VMCTL_PROFILE:=okc-vm-control}"
CAP_H=${VMCTL_DAILY_CAP_H:-8}
# one-day override approved by Yannic: VMCTL_CAP_OVERRIDE="YYYY-MM-DD:H" (UTC date) in vmctl.conf
[[ "${VMCTL_CAP_OVERRIDE:-}" == "$(date -u +%F):"* ]] && CAP_H=${VMCTL_CAP_OVERRIDE#*:}
mkdir -p "$(dirname "$LOG")"
n() { "$NEBIUS" --profile "$VMCTL_PROFILE" "$@"; }
state() { n compute instance get --id "$VMCTL_INSTANCE_ID" --format json 2>/dev/null \
            | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("status",{}).get("state","UNKNOWN"))'; }
hours_today() {  # sum of start->stop intervals overlapping today (UTC); an open interval counts up to now
  python3 - "$LOG" <<'EOF2'
import sys, datetime as dt
now = dt.datetime.now(dt.timezone.utc)
d0 = now.replace(hour=0, minute=0, second=0, microsecond=0); tot = 0.0; t0 = None
try: lines = open(sys.argv[1]).read().split('\n')
except FileNotFoundError: lines = []
def add(a, b):
    global tot
    a = max(a, d0)
    if b > a: tot += (b - a).total_seconds()
for l in lines:
    p = l.split()
    if len(p) < 2: continue
    t = dt.datetime.fromisoformat(p[0])
    if p[1] == 'START': t0 = t0 or t
    elif p[1] in ('STOP', 'STOPPED') and t0: add(t0, t); t0 = None
if t0: add(t0, now)
print(f"{tot/3600:.2f}")
EOF2
}
last_event() { awk '$2=="START"||$2=="STOP"||$2=="STOPPED"{e=$2} END{print e}' "$LOG" 2>/dev/null; }
note_stopped() {  # $1 = current state; close an open interval the VM ended by itself (idle shutdown / preemption)
  [[ "$1" == STOPPED && "$(last_event)" == START ]] && echo "$(now) STOPPED observed (idle shutdown or preemption)" >>"$LOG"
  return 0
}
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
case "${1:-status}" in
  status) s=$(state); note_stopped "$s"; echo "state $s  started-today $(hours_today) h (cap ${CAP_H} h)";;
  start)
    s=$(state); note_stopped "$s"; h=$(hours_today)
    if [[ "${2:-}" != "--force" ]] && python3 -c "import sys; sys.exit(0 if float('$h') >= float('$CAP_H') else 1)"; then
      echo "vmctl: today's ${h} h already reach the ${CAP_H} h cap; ask Yannic (or --force with his OK)"; exit 3; fi
    [[ "$s" == RUNNING ]] && { echo "vmctl: already RUNNING"; exit 0; }
    # Yannic 2026-10-29 04:33 Berlin: no auto-start; start only for a reviewed BATCH. h200/HOLD_START blocks every caller
    # (keeper, ensure, fillers, agents); the orchestrator removes it when the batch is listed in to_kernellab/ and price <= cap.
    [[ -e "$HERE/HOLD_START" ]] && { echo "vmctl: start HELD by h200/HOLD_START (batch mode, Yannic 10-29): append work to h200/next_window/queue.txt; the orchestrator starts the box for a batch"; exit 7; }
    [[ "$s" == STARTING ]] && { echo "vmctl: a start is already in progress (STARTING); not issuing another"; exit 6; }
    # Yannic 2026-10-28: "try once every hour or so to restart the VM. If you get an error wait." -> one attempt per 60 min, for every caller
    LA="$HERE/results/.last_start_attempt"
    if [[ "${2:-}" != "--force" && -f "$LA" ]] && (( $(date +%s) - $(stat -c %Y "$LA") < 3600 )); then
      echo "vmctl: last start attempt $(( ($(date +%s) - $(stat -c %Y "$LA")) / 60 )) min ago; waiting (one attempt per hour)"; exit 6; fi
    touch "$LA"
    n compute instance start --id "$VMCTL_INSTANCE_ID" >/dev/null && echo "$(now) START by orchestrator (was $s)" >>"$LOG" \
      && echo "vmctl: start requested (was $s); log $LOG";;
  stop)
    n compute instance stop --id "$VMCTL_INSTANCE_ID" >/dev/null && echo "$(now) STOP by orchestrator" >>"$LOG" \
      && echo "vmctl: stop requested; log $LOG";;
  *) echo "usage: $0 status|start|stop [--force]"; exit 2;;
esac
