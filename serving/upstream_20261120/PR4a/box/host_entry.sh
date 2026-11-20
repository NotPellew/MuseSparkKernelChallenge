#!/usr/bin/env bash
# T3 invokes this once on the VM host after the exclusive queue guard is ready.
set -Eeuo pipefail
box=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd "$box/../../../.." && pwd -P)
source "$box/config.sh"
source "$box/seal_check.sh"
seal=${1:?expected release seal}
invalid() { echo "PR4A VERDICT INVALID $*"; exit 3; }
verify_seal "$seal" || invalid 'seal mismatch'
if [[ ${2:-} == --check ]]; then
    bash "$repo/$packet_rel/run.sh" --check "$repo" "$repo/serving/sglang_upstream"
    exit
fi

deadline=${2:?absolute 120-minute stop deadline}
now=$(date +%s)
[[ $deadline =~ ^[0-9]{10}$ ]] || invalid 'invalid deadline'
t0=$((deadline - cap))
(( t0 <= now && now < t0 + setup_end )) || invalid 'outside setup window'
gate="$repo/$gate_rel"
out="$repo/$evidence_rel"
work="$repo/$work_rel"
join_by=$((now + 175))
while [[ ! -f "$gate/ready" ]]; do
    (( $(date +%s) < join_by && $(date +%s) < t0 + setup_end )) || invalid 'guard did not join'
    sleep 1
done
read -r ready_seal ready_at < "$gate/ready"
[[ $ready_seal == "$seal" && $ready_at =~ ^[0-9]{10}$ ]] || invalid 'bad guard receipt'
(( ready_at >= t0 && ready_at <= $(date +%s) )) || invalid 'stale guard receipt'
mkdir "$gate/claim" || invalid 'repeated host entry'
printf '%s %s\n' "$seal" "$deadline" > "$gate/started.tmp"
mv -T "$gate/started.tmp" "$gate/started"

docker=(docker)
container="pr4a-${seal:0:12}"
container_requested=0
checkpoint_pid=
owns_work=0
checkpoint() {
    (( owns_work )) && [[ -d "$work/packet" ]] || return 0
    # Copy top-level raw evidence atomically per file. The final pass runs
    # after the writers stop. Sources and JIT caches stay on the VM disk.
    flock -w 25 "$work/checkpoint.lock" timeout 25 nice -n 10 ionice -c 3 \
        rsync -a --no-owner --no-group --modify-window=-1 --exclude='*/' "$work/packet/" "$out/packet/"
}
finish() {
    local rc=$?
    trap - EXIT
    trap '' TERM INT HUP
    if (( container_requested )); then
        timeout 20 "${docker[@]}" rm -f "$container" || rc=3
    fi
    if [[ -n $checkpoint_pid ]]; then
        kill "$checkpoint_pid" 2>/dev/null || true
        wait "$checkpoint_pid" 2>/dev/null || true
    fi
    checkpoint || rc=3
    if (( rc != 0 )); then rc=3; fi
    printf '%s\n' "$rc" > "$gate/done.tmp"
    mv -T "$gate/done.tmp" "$gate/done"
    exit "$rc"
}
trap finish EXIT
trap 'exit 3' TERM INT HUP
mkdir "$out"
mkdir "$work"
owns_work=1
mkdir "$out/packet"
exec >>"$out/host.log" 2>&1
date -u
printf 'seal=%s t0=%s deadline=%s\n' "$seal" "$t0" "$deadline"
nvidia-smi --query-gpu=name,driver_version,mig.mode.current,clocks.sm,clocks.mem \
    --format=csv,noheader > "$out/host-gpu.csv"
if ! timeout 10 docker info >/dev/null 2>&1; then docker=(sudo -n docker); fi
timeout 10 "${docker[@]}" info >/dev/null
timeout 15 "${docker[@]}" image inspect --format '{{.Id}} {{.Architecture}}' "$image" > "$out/image.txt" \
    || invalid 'sealed judge image absent from the VM cache'
grep -q ' amd64$' "$out/image.txt" || invalid 'unexpected image architecture'
if timeout 10 "${docker[@]}" container inspect "$container" >/dev/null 2>&1; then
    invalid 'container name already exists'
fi

(
    while :; do
        checkpoint || printf '%s checkpoint copy incomplete\n' "$(date -u +%FT%TZ)"
        sleep 10
    done
) >> "$out/checkpoint.log" 2>&1 &
checkpoint_pid=$!

mounts=(-v "$repo:/repo:ro" -v "$work:/work" -v "$out:/evidence")
if [[ -d /opt/nvidia/nsight-systems ]]; then
    mounts+=(-v /opt/nvidia/nsight-systems:/host-nsys:ro)
fi
left=$((t0 + work_end - $(date +%s)))
(( left > 0 )) || invalid 'measurement window exhausted'
container_requested=1
timeout --kill-after=5s "${left}s" "${docker[@]}" run --name "$container" --pull=never \
    --gpus device=0 --ipc=host --network none "${mounts[@]}" \
    --entrypoint /bin/bash "$image" "/repo/$box_rel/container.sh" "$deadline"
[[ $(cat "$out/measurement.rc") == 0 && -s "$work/packet/finished-utc.txt" ]] || invalid 'incomplete measurement'
echo 'PR4A body and scorer completed'
