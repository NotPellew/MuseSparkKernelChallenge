#!/usr/bin/env bash
# T3 operator on this PC. One release of a fresh, stopped instance, across all control directories.
set -Eeuo pipefail
set +x
umask 077
box=$(realpath "$(dirname "$0")")
repo=$(realpath "$box/../../../..")
relbox=serving/m0e_v2i_20261118/E/box6b
dir=$(realpath -e "${CONTROL_DIR:?provisioned absolute PC control directory}")
seal=${1:?independently reviewed packet md5}
key=${SSH_KEY:-/home/yannic/.ssh/okc_h200}
[[ $# == 1 && $seal =~ ^[a-f0-9]{32}$ && ${HOUR_AND_IDLE_CHECKED:-} == yes ]]
[[ -r $key && -s $dir/owned.json && ! -e $dir/release.json && ! -e $dir/fuse.intent && ! -e $dir/cleanup.json ]]
ctl=(python3 -B "$box/control_provider.py")
armed=0
watcher=
unit=
stop_watcher() {
    if [[ -n $watcher ]]; then
        kill -TERM -- "-$watcher" 2>/dev/null || :
        wait "$watcher" 2>/dev/null || :
        watcher=
    fi
}
cleanup() {
    rc=$?
    trap - EXIT TERM INT HUP
    set +e
    stop_watcher
    if ((armed)); then
        # Start cleanup in the independent user service even on a normal exit.
        # If this shell dies before here, the already armed timer runs it at the fuse epoch.
        systemctl --user start --no-block "$unit.service" || bash "$box/provider-stop.sh" "$dir"
        until [[ -s $dir/cleanup.json ]]; do
            stop_limit=$deadline
            if [[ -s $dir/stop.json ]]; then
                stop_limit=$(python3 -B -c 'import sys,json;print(json.load(open(sys.argv[1]))["stopped_confirmed_epoch"]+300)' "$dir/stop.json") || exit 3
            fi
            if (( $(date -u +%s) > stop_limit )); then
                echo "Provider deadline exceeded. Independent cleanup continues. Check cleanup.log and the recorded IDs immediately." >&2
                exit 3
            fi
            sleep 2
        done
        python3 -B - "$dir" <<'PY' || rc=3
import sys,json
from pathlib import Path
d=Path(sys.argv[1])
s=json.loads((d/'stop.json').read_text()); c=json.loads((d/'cleanup.json').read_text())
assert c['absent']==json.loads((d/'owned.json').read_text())['ids']
assert s['state']=='STOPPED' and s['deadline_epoch'] is not None and s['stopped_confirmed_epoch']<=s['deadline_epoch']
assert c['deleted_confirmed_epoch']<=c['cleanup_deadline_epoch']
PY
    elif [[ ! -s $dir/cleanup.json ]]; then
        "${ctl[@]}" abandon "$dir" || rc=3
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 3' TERM INT HUP
exec 9>"$dir/operator.lock"
flock -n 9 || { trap - EXIT; exit 3; }
bash "$box/run.sh" "$seal" --check >/dev/null
command -v rsync >/dev/null
command -v ssh >/dev/null
test -e "$repo/h200/HOLD_START"
hour="$repo/h200/results/.last_start_attempt"
campaign="$repo/h200/results/.m0ee6b_start_attempt"
[[ -e $hour && ! -e $campaign ]]
(( $(date -u +%s) - $(stat -c %Y "$hour") >= 3600 ))
bash "$box/provider_test.sh" "$dir/fuse-rehearsal" > "$dir/fuse-rehearsal.log"
probe_unit=$(python3 -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["unit"]+"-identity")' "$dir/owned.json")
systemd-run --user --unit="$probe_unit" --wait --collect --pipe /bin/bash "$box/provider-stop.sh" "$dir" --probe
test -s "$dir/stop-probe.json"
"${ctl[@]}" release "$dir" "$seal" > "$dir/epochs"
read -r release body fuse deadline unit < "$dir/epochs"
bash "$box/arm-fuse.sh" "$dir"
armed=1
# The slot is claimed only after actual read-back; no transport failure can permit a repeat.
now=$(date -u +%s)
(( now <= release ))
sleep "$((release-now))"
now=$(date -u +%s)
(( release <= now && now <= release+2 ))
[[ -e $repo/h200/HOLD_START && ! -e $campaign ]]
(( now - $(stat -c %Y "$hour") >= 3600 ))
( set -C; echo "$seal $release" > "$campaign" )
( set -C; echo "$release" > "$dir/start.claimed" )
touch "$hour"
mv "$dir/release.pending" "$dir/release.json"
"${ctl[@]}" start "$dir"
ready_limit=$((release+600))
ip=-
while (( $(date -u +%s) < ready_limit )); do
    ip=$("${ctl[@]}" address "$dir") || ip=-
    [[ $ip == - ]] || break
    sleep 2
done
[[ $ip != - ]]
host="okc@$ip"
# Bind each fresh host key to this provider instance's IP and a run-private known_hosts.
ssh_args=(ssh -F /dev/null -i "$key" -o IdentitiesOnly=yes -o ForwardAgent=no -o BatchMode=yes
    -o "UserKnownHostsFile=$dir/known_hosts" -o StrictHostKeyChecking=accept-new -o ConnectionAttempts=1
    -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o LogLevel=ERROR)
remote=("${ssh_args[@]}" "$host")
printf -v rshell '%q ' "${ssh_args[@]}"
rs=(rsync -rt --partial --rsync-path='sudo -n rsync' -e "$rshell")
ready=0
while (( $(date -u +%s) < ready_limit )); do
    if "${remote[@]}" 'set -eu; mountpoint -q /mnt/muse6; test "$(findmnt -rn -o MAJ:MIN /mnt/muse6)" = "$(lsblk -dnro MAJ:MIN /dev/disk/by-id/virtio-muse6data)"; sudo -n docker info >/dev/null 2>&1; test "$(systemctl show okc-idle.timer -p LoadState --value)" = not-found; test ! -e /home/okc/okc_dev/NO_IDLE_SHUTDOWN'; then
        ready=1
        break
    fi
    sleep 2
done
(( ready ))
guest=/mnt/muse6/results/m0ee6b_20261118_measure
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
"${remote[@]}" "bash -se -- '$image'" <<'BOOT_IMAGE'
set -eu
mkdir /mnt/muse6/repo /mnt/muse6/results
now=$(date -u +%s)
( set -C; echo "$now" > /mnt/muse6/image-start.epoch )
sudo -n systemd-run --quiet --unit=muse6b-image-pull --collect /bin/bash -c '
    docker pull "$1" > /mnt/muse6/image-early.log 2>&1
    ret=$?
    printf "%s %s\n" "$ret" "$(date -u +%s)" > /mnt/muse6/image-finish.pending
    mv /mnt/muse6/image-finish.pending /mnt/muse6/image-finish
    exit "$ret"
' bash "$1"
BOOT_IMAGE
( cd "$repo"; awk '{print $2}' "$box/SEALED.md5"; echo "$relbox/SEALED.md5" ) > "$dir/files.txt"
bounded() {
    end=$1
    shift
    left=$((end-$(date -u +%s)))
    ((left>0)) || return 124
    timeout -k 2 "$left" "$@"
}
bounded "$body" "${rs[@]}" --files-from="$dir/files.txt" "$repo/" "$host:/mnt/muse6/repo/"
bounded "$body" "${remote[@]}" 'set -C; cat > /mnt/muse6/release.json' < "$dir/release.json"
mkdir "$dir/raw"
mirror() {
    # Publish completed reports to PC while the guest is on its next arm; also retain cheap in-flight evidence.
    for arm in E B stock; do
        while (( $(date -u +%s) < body )); do
            if "${remote[@]}" "sudo -n test -s $guest/trace-$arm/READY"; then
                mkdir -p "$dir/raw/trace-$arm"
                "${rs[@]}" "$host:$guest/trace-$arm/" "$dir/raw/trace-$arm/" && break
            fi
            "${rs[@]}" --exclude='*.nsys-rep' --exclude='*.qdstrm' "$host:$guest/" "$dir/raw/" >/dev/null 2>&1 || :
            sleep 3
        done
    done
}
# A separate process group lets final reconciliation stop in-flight rsync/ssh children as well.
set -m
mirror > "$dir/mirror.log" 2>&1 &
watcher=$!
set +m
guest_rc=0
bounded "$((body+8))" "${remote[@]}" "sudo -n bash /mnt/muse6/repo/$relbox/run.sh $seal /mnt/muse6/models /mnt/muse6/release.json $guest" > "$dir/guest.log" 2>&1 || guest_rc=$?
# A failed or partial run still gets its bounded final mirror. Stop the background mirror before final reconciliation.
stop_watcher
cutoff=$((fuse-10))
# Exclude partial stock reports on budget expiry. All stock control files, including BEGIN and budget-stop, still copy.
exclude=()
if ! bounded "$cutoff" "${remote[@]}" "sudo -n test -s $guest/trace-stock/READY"; then
    exclude+=(--exclude='/trace-stock/*.nsys-rep' --exclude='/trace-stock/*.qdstrm')
fi
bounded "$cutoff" "${rs[@]}" "${exclude[@]}" "$host:$guest/" "$dir/raw/"
((guest_rc==0))
grep -Fxq 'M0E6B VERDICT CAPTURES_DURABLE' "$dir/guest.log"
echo "PC raw results received; provider STOPPED + deletion receipts follow in CONTROL_DIR."

