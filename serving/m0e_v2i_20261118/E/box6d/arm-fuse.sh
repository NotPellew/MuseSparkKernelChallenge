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
[[ $(loginctl show-user "$(id -u)" -p Linger --value) == yes ]]
umask 077
units="$HOME/.config/systemd/user"
mkdir -p -- "$units"
for suffix in service timer; do
    [[ ! -e "$units/$unit.$suffix" && ! -L "$units/$unit.$suffix" ]]
done
( set -C; echo "$unit" > "$dir/fuse.intent" )
# Quote systemd arguments, disable environment expansion, and escape literal specifiers.
command_line=$(python3 -B -c 'import json,sys; print(" ".join(json.dumps(arg, ensure_ascii=False).replace("%", "%%") for arg in sys.argv[1:]))' "$box/provider-stop.sh" "$dir")
( set -C
  cat > "$units/$unit.service" <<UNIT
[Unit]
Description=Stop the six-layer profile node and clean up its resources
StartLimitIntervalSec=0

[Service]
Type=oneshot
Environment=MUSE6_FUSE_SERVICE=$unit.service
ExecStart=:/bin/bash $command_line
Restart=on-failure
RestartSec=2s
TimeoutStartSec=infinity

[Install]
WantedBy=default.target
UNIT
  cat > "$units/$unit.timer" <<UNIT
[Unit]
Description=Six-layer profile stop deadline

[Timer]
OnCalendar=$calendar
AccuracySec=1s
RandomizedDelaySec=0
Persistent=true
Unit=$unit.service

[Install]
WantedBy=timers.target
UNIT
)
systemctl --user daemon-reload
systemctl --user enable "$unit.service"
systemctl --user enable --now "$unit.timer"
sync "$units/$unit.service" "$units/$unit.timer" "$units/default.target.wants" "$units/timers.target.wants" "$units"
for suffix in timer service; do
    name="$unit.$suffix"
    [[ $(systemctl --user is-enabled "$name") == enabled ]]
    [[ $(systemctl --user show "$name" -p FragmentPath --value) == "$units/$name" ]]
done
[[ $(systemctl --user is-active "$unit.timer") == active ]]
# Only the timer is started at release. Boot also activates the enabled service to recover an interrupted stop.
[[ $(systemctl --user is-active "$unit.service" || :) == inactive ]]
[[ $(systemctl --user show "$unit.timer" -p Persistent --value) == yes ]]
next=$(systemctl --user show "$unit.timer" -p NextElapseUSecRealtime --value)
test "$(date -d "$next" +%s)" = "$fuse"
systemctl --user show "$unit.service" -p ExecStart --value | grep -F -- "$box/provider-stop.sh $dir" >/dev/null
echo "FUSE_VERIFIED unit=$unit fuse=$fuse" > "$dir/fuse.txt"
cat "$dir/fuse.txt"

