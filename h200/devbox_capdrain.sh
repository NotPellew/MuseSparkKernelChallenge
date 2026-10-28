#!/usr/bin/env bash
# Daily-cap drain (Yannic 2026-10-28: "8 hours for now ... If there is work queued at the 8h mark let it finish").
# Once today's started hours reach the vmctl cap, no new work is accepted (devbox_ensure exits 3, the fillers stop), the
# VM's queue drains, and as soon as nothing is queued or running and no `run` holds the GPU lock, the VM is stopped.
# Run by the okc-devbox-capdrain user timer every 2 min. EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
full=$(bash h200/vmctl.sh status 2>/dev/null); st=$(awk '{print $2}' <<<"$full")
[[ "$st" == RUNNING ]] || exit 0
hc=$(sed -n 's/.*started-today \([0-9.]*\) h (cap \([0-9.]*\) h).*/\1 \2/p' <<<"$full")
python3 -c "import sys; a,b=map(float,'$hc'.split()); sys.exit(0 if a >= b else 1)" 2>/dev/null || exit 0
exec 9>/tmp/okc_devbox_ensure.lock; flock -n 9 || exit 0
info=$(ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p '
  D=/home/okc/okc_dev; q=$(grep -lsx queued "$D"/jobs/*/state | wc -l); r=$(grep -lsx running "$D"/jobs/*/state | wc -l)
  held=0; [ -e "$D/run.lock" ] && ! flock -n -x "$D/run.lock" true 2>/dev/null && held=1
  echo "$q $r $held"' 2>/dev/null) || exit 0
read -r nq nr held <<<"$info"
mark=/tmp/okc_capdrain_noted_$(date -u +%F)
if [[ "${nq:-1}" == 0 && "${nr:-1}" == 0 && "${held:-1}" == 0 ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) STOP by capdrain (cap reached at $hc, queue drained)" >> h200/results/vmctl.log
  logger -t okc-devbox-capdrain "cap reached and queue drained: stopping the dev box"
  bash h200/vmctl.sh stop >/dev/null 2>&1
  touch /tmp/okc_capdrain_stopped_$(date -u +%F)
elif [[ ! -e "$mark" ]]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) CAP reached ($hc): draining $nq queued + $nr running, no new work accepted" >> h200/results/vmctl.log
  touch "$mark"
fi
exit 0
