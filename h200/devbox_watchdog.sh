#!/usr/bin/env bash
# External safety net for the PREEMPTIBLE H200 dev box (runs on Yannic's machine from a systemd user timer every
# 15 min; no LLM involved). If the VM is RUNNING but its job queue has had no queued/running job and no job activity
# for WATCHDOG_IDLE_MIN minutes (default 30, longer than the VM's own 20-min idle shutdown, so this only fires when
# that one failed), stop it via the okc-vm-control service account. Logged to h200/results/vmctl.log + journald.
set -uo pipefail
cd "$(dirname "$0")/.."
IDLE_MIN=${WATCHDOG_IDLE_MIN:-30}
exec 9>/tmp/okc_devbox_ensure.lock; flock -n 9 || exit 0      # an ensure/start is in progress: leave it alone
st=$(bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}')
[[ "$st" == RUNNING ]] || exit 0
info=$(ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p '
  D=/home/okc/okc_dev; up=$(cut -d. -f1 /proc/uptime); now=$(date +%s)
  busy=0; grep -qsxE "queued|running" "$D"/jobs/*/state && busy=1
  nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q . && busy=1
  last=$(find "$D/jobs" -maxdepth 2 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  [ -z "$last" ] && last=$(( now - up ))
  echo "$busy $(( (now - last) / 60 )) $(( up / 60 ))"' 2>/dev/null) || exit 0   # unreachable: let the VM's own timer handle it
read -r busy idle_min up_min <<<"$info"
if [[ "$busy" == 0 && "${idle_min:-0}" -ge "$IDLE_MIN" && "${up_min:-0}" -ge "$IDLE_MIN" ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) STOP by watchdog (no jobs for ${idle_min} min, up ${up_min} min)" >> h200/results/vmctl.log
  logger -t okc-devbox-watchdog "stopping idle dev box (no jobs for ${idle_min} min)"
  ~/.nebius/bin/nebius --profile okc-vm-control compute instance stop --id "$(sed -n 's/^VMCTL_INSTANCE_ID=//p' h200/vmctl.conf)" >/dev/null 2>&1
fi
