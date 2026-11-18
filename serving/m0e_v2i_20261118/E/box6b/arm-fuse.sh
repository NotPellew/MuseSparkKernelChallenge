#!/usr/bin/env bash
# PC user manager. Both the rehearsal and live release use this entry.
set -euo pipefail
box=$(realpath "$(dirname "$0")")
dir=$(realpath -e "$1")
read -r unit fuse < <(python3 -B - "$dir" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
print(json.loads((p/'owned.json').read_text())['unit'],json.loads((p/'release.pending').read_text())['stop_fuse_epoch'])
PY
)
[[ $unit =~ ^muse6b-[0-9a-f]{16}-stop$ && $fuse =~ ^[0-9]+$ ]]
(( $(date -u +%s) < fuse ))
calendar=$(date -u -d "@$fuse" '+%Y-%m-%d %H:%M:%S UTC')
( set -C; echo "$unit" > "$dir/fuse.intent" )
systemd-run --user --unit="$unit" --on-calendar="$calendar" --timer-property=AccuracySec=1s \
    --timer-property=RandomizedDelaySec=0 --timer-property=Persistent=yes \
    --property=Type=oneshot --property=Restart=on-failure --property=RestartSec=2s \
    --property=TimeoutStartSec=infinity /bin/bash "$box/provider-stop.sh" "$dir"
systemctl --user is-active --quiet "$unit.timer"
next=$(systemctl --user show "$unit.timer" -p NextElapseUSecRealtime --value)
test "$(date -d "$next" +%s)" = "$fuse"
systemctl --user show "$unit.service" -p ExecStart --value | grep -F -- "$box/provider-stop.sh $dir" >/dev/null
echo "FUSE_VERIFIED unit=$unit fuse=$fuse" > "$dir/fuse.txt"
cat "$dir/fuse.txt"

