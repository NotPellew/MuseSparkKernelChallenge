#!/bin/bash
IDLE_MIN=20 GRACE_MIN=15 FLAG_MAX_MIN=90
D=/home/okc/okc_dev
# the keep-up flag only counts while it is fresh (a forgotten flag must not keep the box billing all night)
[ -e "$D/NO_IDLE_SHUTDOWN" ] && [ $(( $(date +%s) - $(stat -c %Y "$D/NO_IDLE_SHUTDOWN") )) -lt $(( FLAG_MAX_MIN * 60 )) ] && exit 0
now=$(date +%s); boot=$(( now - $(cut -d. -f1 /proc/uptime) )); last=$boot
if [ -d "$D/jobs" ]; then
  grep -qsxE 'queued|running' "$D"/jobs/*/state && exit 0
  t=$(find "$D/jobs" -maxdepth 2 -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  [ -n "$t" ] && [ "$t" -gt "$last" ] && last=$t
fi
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q . && exit 0
who | grep -q . && exit 0                       # an interactive (tty) login keeps it up
[ $(( now - boot )) -lt $(( GRACE_MIN * 60 )) ] && exit 0
[ $(( now - last )) -lt $(( IDLE_MIN * 60 )) ] && exit 0
logger -t okc-idle "no work for ${IDLE_MIN} min (last activity $(date -u -d @$last +%H:%MZ)) -> poweroff"
/sbin/shutdown -h now "okc-idle: no work for ${IDLE_MIN} min"
