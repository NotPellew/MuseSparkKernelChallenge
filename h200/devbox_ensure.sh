#!/usr/bin/env bash
# Make sure the PREEMPTIBLE H200 dev box (alias okc-h200p) is up and its okc_dev container + job worker run, so an
# agent can queue jobs. Run it right before `remote_dev.sh sync/queue okc-h200p`. Policy (Yannic 2026-10-28): the
# VM runs as much as needed but as little as possible. It powers itself off after 20 idle minutes
# (h200/h100_cloud_init.yaml), and this script starts it again only when someone has work, within vmctl.sh's daily
# cap. Idempotent and serialised (flock), so two agents calling it at once start the VM only once.
# Exit codes: 0 up and ready · 3 daily cap reached (ask the orchestrator / Yannic) · 4 odd VM state · 5 ssh or
# container failed · 6 a start was attempted < 60 min ago or one is in progress (Yannic: once an hour): WAIT, do not retry.
set -uo pipefail
cd "$(dirname "$0")/.."
exec 9>/tmp/okc_devbox_ensure.lock
flock 9
state() { bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}'; }
wait_state() {  # wait_state WANT SECONDS
  local t=0 s
  while (( t < $2 )); do s=$(state); [[ "$s" == "$1" ]] && return 0; sleep 10; t=$((t + 10)); done
  return 1
}
s=$(state)
cap_full=$(bash h200/vmctl.sh status 2>/dev/null | sed -n 's/.*started-today \([0-9.]*\) h (cap \([0-9.]*\) h).*/\1 \2/p')
if [[ "$s" == RUNNING ]] && python3 -c "import sys; a,b=map(float,'$cap_full'.split()); sys.exit(0 if a >= b else 1)" 2>/dev/null; then
  echo "devbox: DAILY CAP reached ($cap_full): no new jobs; the queued ones drain, then the VM pauses. Append new work to h200/next_window/queue.txt."; exit 3; fi
case "$s" in
  RUNNING) ;;
  STOPPING) wait_state STOPPED 300 || { echo "devbox: stuck in STOPPING"; exit 4; } ;&
  STOPPED)
    bash h200/vmctl.sh start || { rc=$?; [[ $rc == 3 ]] && echo "devbox: PAUSED at the daily cap. Do not force a start. Append the job to h200/next_window/queue.txt (format in its header); it is queued automatically when the next window opens."; exit $rc; }
    wait_state RUNNING 600 || { echo "devbox: did not reach RUNNING within 10 min"; exit 4; } ;;
  STARTING|CREATING|UPDATING) wait_state RUNNING 600 || { echo "devbox: did not reach RUNNING ($s); a start is pending at Nebius (no capacity?). Wait, do not retry: the hourly keeper handles it."; exit 6; } ;;
  *) echo "devbox: unexpected VM state '$s'"; exit 4 ;;
esac
timeout 420 bash -c 'until ssh -o ConnectTimeout=8 -o BatchMode=yes okc-h200p true 2>/dev/null; do sleep 10; done' \
  || { echo "devbox: ssh not reachable"; exit 5; }
st=$(bash h200/remote_dev.sh status okc-h200p 2>/dev/null)
if ! grep -q "^container: *okc_dev running" <<<"$st" || ! grep -q "^job worker: *running" <<<"$st"; then
  echo "devbox: (re)starting okc_dev + worker"
  # files written by the root container block the full-repo rsync of `up` (2026-10-28): hand them back to okc first
  ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p "sudo -n chown -R okc:okc /home/okc/MuseSparkKernelChallenge" >/dev/null 2>&1 || true
  # keep the whole `up` output (host checks, clock lock, clock gate): it went to /dev/null until 2026-10-29, so a lock
  # that did not hold could not be told from the logs (ncu_proj/ANALYSIS.md section 0)
  mkdir -p h200/results/up_logs; ulog="h200/results/up_logs/up_$(date -u +%Y%m%dT%H%M%SZ).log"
  bash h200/remote_dev.sh up okc-h200p >"$ulog" 2>&1 || { echo "devbox: remote_dev.sh up failed (log $ulog)"; exit 5; }
  g="$(grep -o 'CLOCK_GATE [A-Z]* .*' "$ulog" | tail -1 | cut -c1-400)"
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) up: ${g:-no CLOCK_GATE line} (log $ulog)" >> h200/results/vmctl.log
fi
st=$(bash h200/remote_dev.sh status okc-h200p 2>/dev/null)
grep -E "^(container|job worker|queue):" <<<"$st" | sed 's/^/devbox: /'
grep -E "^clock gate:" <<<"$st" | cut -c1-200 | sed 's/^/devbox: /'
echo "devbox: READY (okc-h200p)"
