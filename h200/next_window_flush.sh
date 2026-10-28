#!/usr/bin/env bash
# Enqueue the jobs collected in h200/next_window/queue.txt once the dev box is RUNNING again within the daily cap.
# Never starts the VM. Run by the local okc-devbox-watchdog timer (every 15 min), before the speculative filler.
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=h200/next_window/queue.txt
[[ -f "$Q" ]] || exit 0
grep -qvE '^\s*(#|$)' "$Q" || exit 0                                   # nothing pending
exec 9>/tmp/okc_devbox_ensure.lock; flock -n 9 || exit 0
st=$(bash h200/vmctl.sh status 2>/dev/null)
[[ "$(awk '{print $2}' <<<"$st")" == RUNNING ]] || exit 0
h=$(sed -n 's/.*started-today \([0-9.]*\) h (cap \([0-9.]*\) h).*/\1 \2/p' <<<"$st")
python3 -c "import sys; a,b=map(float,'$h'.split()); sys.exit(0 if a < b else 1)" 2>/dev/null || exit 0
rs=$(bash h200/remote_dev.sh status okc-h200p 2>/dev/null)   # (not `| grep -q`: with pipefail the early grep exit fails the pipeline)
grep -q "^job worker: *running" <<<"$rs" || exit 0   # needs `up` first (devbox_ensure does it)
while IFS= read -r line; do
  ln=${line%%:*}; spec=${line#*:}
  IFS='|' read -r label tmo lane sync cmd <<<"$spec"
  [[ -n "$label" && -n "$tmo" && -n "$cmd" ]] || { sed -i "${ln}s/^/#BAD /" "$Q"; continue; }
  [[ -n "$sync" && "$sync" != "-" ]] && bash h200/remote_dev.sh sync --host okc-h200p $sync >/dev/null 2>&1
  flag=(); case "$lane" in s) flag=(--shared);; cpu) flag=(--cpu);; esac
  id=$(bash h200/remote_dev.sh queue okc-h200p --timeout "$tmo" "${flag[@]}" --label "nw-$label" -- bash -lc "$cmd" 2>/dev/null | tail -1)
  [[ -n "$id" ]] || break
  sed -i "${ln}s/^/#QUEUED $id $(date -u +%H:%MZ) /" "$Q"
  echo "$(date -u +%Y-%m-%dT%H:%M:%S+00:00) NEXTWIN $id $label" >> h200/results/vmctl.log
done < <(grep -n -vE '^\s*(#|$)' "$Q")
exit 0
