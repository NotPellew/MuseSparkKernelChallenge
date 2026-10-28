#!/usr/bin/env bash
# External safety net for the PREEMPTIBLE H200 dev box (runs on Yannic's machine from a systemd user timer every
# 15 min; no LLM involved). If the VM is RUNNING but its job queue has had no queued/running job, no `run` holding the
# GPU run lock and no job / run activity for WATCHDOG_IDLE_MIN minutes (default 30, longer than the VM's own 20-min
# idle shutdown, so this only fires when that one failed), stop it via the okc-vm-control service account. A GPU
# process with no job and no run lock behind it (a leaked server or orphan, which blocks the VM's own idle shutdown)
# counts as idle after WATCHDOG_LEAK_MIN minutes (default 90). Logged to h200/results/vmctl.log + journald.
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT (bash reads scripts incrementally).
set -uo pipefail
cd "$(dirname "$0")/.."
IDLE_MIN=${WATCHDOG_IDLE_MIN:-30}
LEAK_MIN=${WATCHDOG_LEAK_MIN:-90}
exec 9>/tmp/okc_devbox_ensure.lock; flock -n 9 || exit 0      # an ensure/start is in progress: leave it alone
full=$(bash h200/vmctl.sh status 2>/dev/null); st=$(awk '{print $2}' <<<"$full")
[[ "$st" == RUNNING ]] || exit 0
# daily cap reached while running (Yannic 2026-10-28: "Pause the H200 at the 8 hour mark"): stop now. Queued VM jobs stay
# queued on the VM disk and run in the next window; an in-flight job is lost (the worker marks it rc 96 on restart).
hc=$(sed -n 's/.*started-today \([0-9.]*\) h (cap \([0-9.]*\) h).*/\1 \2/p' <<<"$full")
if python3 -c "import sys; a,b=map(float,'$hc'.split()); sys.exit(0 if a >= b else 1)" 2>/dev/null; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) STOP by watchdog (daily cap: $hc)" >> h200/results/vmctl.log
  logger -t okc-devbox-watchdog "daily cap reached ($hc): stopping the dev box"
  ~/.nebius/bin/nebius --profile okc-vm-control compute instance stop --id "$(sed -n 's/^VMCTL_INSTANCE_ID=//p' h200/vmctl.conf)" >/dev/null 2>&1
  exit 0
fi
info=$(ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p '
  D=/home/okc/okc_dev; up=$(cut -d. -f1 /proc/uptime); now=$(date +%s)
  jobs=0; grep -qsxE "queued|running" "$D"/jobs/*/state && jobs=1
  gpu=0; nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q . && gpu=1
  held=0; [ -e "$D/run.lock" ] && ! flock -n -x "$D/run.lock" true 2>/dev/null && held=1   # lslocks truncates paths
  last=$(find "$D/jobs" "$D/run.last" -maxdepth 2 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  [ -z "$last" ] && last=$(( now - up ))
  echo "$jobs $gpu $held $(( (now - last) / 60 )) $(( up / 60 ))"' 2>/dev/null) || exit 0   # unreachable: the VM's own timer handles it
read -r jobs gpu held idle_min up_min <<<"$info"
[[ "$jobs" == 0 && "$held" == 0 && "${idle_min:-0}" -ge "$IDLE_MIN" && "${up_min:-0}" -ge "$IDLE_MIN" ]] || exit 0
if [[ "$gpu" == 1 ]]; then
  (( idle_min >= LEAK_MIN )) || exit 0
  why="GPU process without a job or run lock for ${idle_min} min (leak?), up ${up_min} min"
else
  why="no jobs for ${idle_min} min, up ${up_min} min"
fi
echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) STOP by watchdog ($why)" >> h200/results/vmctl.log
logger -t okc-devbox-watchdog "stopping idle dev box ($why)"
~/.nebius/bin/nebius --profile okc-vm-control compute instance stop --id "$(sed -n 's/^VMCTL_INSTANCE_ID=//p' h200/vmctl.conf)" >/dev/null 2>&1
