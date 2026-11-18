#!/usr/bin/env bash
# On the independent Nebius CPU controller, as root. Persistent across reboot.
set -euo pipefail
box=$(realpath "$(dirname "$0")")
id=$1
release=$2
maximum=$3
cli=$(realpath "$(command -v nebius)")
[[ $EUID == 0 && $id =~ ^[a-zA-Z0-9_-]+$ && $box =~ ^/[a-zA-Z0-9_./-]+$ && $cli =~ ^/[a-zA-Z0-9_./-]+$ ]]
read -r body fuse deadline < <(python3 -B "$box/window.py" epochs "$release" "$maximum")
(( $(date -u +%s) < release ))
unit="muse-six-stop-$release"
calendar=$(date -u -d "@$fuse" '+%F %T UTC')
# Persistent, one-shot calendar timer bound to the immutable provider instance ID.
( set -C
  cat > "/etc/systemd/system/$unit.service" <<EOF
[Unit]
Description=Stop the reviewed six-layer GPU instance
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/bin/bash $box/provider-stop.sh $id $deadline $cli
Restart=on-failure
RestartSec=2
TimeoutStartSec=infinity
EOF
  cat > "/etc/systemd/system/$unit.timer" <<EOF
[Unit]
Description=Independent GPU billing fuse
[Timer]
OnCalendar=$calendar
AccuracySec=1s
RandomizedDelaySec=0
Persistent=yes
Unit=$unit.service
[Install]
WantedBy=timers.target
EOF
)
systemctl daemon-reload
systemctl enable --now "$unit.timer"
systemctl is-active --quiet "$unit.timer"
next=$(systemctl show "$unit.timer" -p NextElapseUSecRealtime --value)
test "$(date -d "$next" +%s)" = "$fuse"
systemctl show "$unit.service" -p ExecStart --value | grep -F -- "$box/provider-stop.sh $id $deadline $cli" >/dev/null
printf 'FUSE_VERIFIED instance=%s release=%s body=%s fuse=%s deadline=%s unit=%s\n' "$id" "$release" "$body" "$fuse" "$deadline" "$unit"

