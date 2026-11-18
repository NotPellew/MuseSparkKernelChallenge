#!/usr/bin/env bash
# OPERATOR ONLY. Execute on the separate provider-hosted CPU controller as root.
# The staged boot and results disks, STOPPED instance and verified SSH alias already exist.
set -euo pipefail
box=$(realpath "$(dirname "$0")")
seal=${1:?reviewed packet seal}
: "${PROJECT:?eu-north1 project}" "${VM_ID:?STOPPED VM}" "${POLICY_ID:?GPU pricing policy}" "${GUEST:?pinned SSH alias}"
: "${STAGE_SHA256:?CPU receipt}" "${CONTROL_DIR:?fresh persistent controller run directory}"
[[ $EUID == 0 && $GUEST =~ ^[A-Za-z0-9_.@-]+$ && $GUEST != -* && $VM_ID =~ ^[A-Za-z0-9_-]+$ ]]
[[ $STAGE_SHA256 =~ ^[0-9a-f]{64}$ && $seal =~ ^[0-9a-f]{32}$ ]]
[[ ${HOUR_AND_IDLE_CHECKED:-} == yes ]]
bash "$box/run.sh" "$seal" --check
mkdir -- "$CONTROL_DIR"
cli=$(realpath "$(command -v nebius)")
# Select only non-sensitive fields of the provider replies.
fields=(python3 -B "$box/provider_fields.py")
"$cli" iam project get --id "$PROJECT" --format json | "${fields[@]}" region >/dev/null
"$cli" compute instance get --id "$VM_ID" --format json |
  "${fields[@]}" instance "$PROJECT" "$POLICY_ID" "$VM_ID" >/dev/null
bid=$("$cli" billing pricing-policy get --id "$POLICY_ID" --format json | "${fields[@]}" bid "$PROJECT")
quote_epoch=$(date -u +%s)
price=$("$cli" billing v1alpha1 calculator estimate --resource-spec-compute-instance-spec-parent-id "$PROJECT" \
  --resource-spec-compute-instance-spec-resources-platform gpu-h200-sxm \
  --resource-spec-compute-instance-spec-resources-preset 8gpu-128vcpu-1600gb \
  --resource-spec-compute-instance-spec-preemptible-on-preemption STOP --format json |
  "${fields[@]}" price)
release=$(( $(date -u +%s) + 15 ))
read -r body fuse deadline < <(python3 -B "$box/window.py" epochs "$release" "$bid")
bash "$box/arm-fuse.sh" "$VM_ID" "$release" "$bid" | tee "$CONTROL_DIR/fuse.txt"
cd "$box"
python3 -B - "$release" "$quote_epoch" "$price" "$bid" "$VM_ID" "$STAGE_SHA256" > "$CONTROL_DIR/release.json" <<'PY'
import json,sys
from window import epochs,window
r,q,price,bid,vm,stage=sys.argv[1:]
r=int(r)
b,f,d=epochs(r,bid)
receipt=dict(start_request_epoch=r,body_end_epoch=b,stop_fuse_epoch=f,deadline_epoch=d,
             quote_epoch=int(q),usd_per_gpu_hour=price,provider_max_usd_per_gpu_hour=bid,
             instance_id=vm,stage_sha256=stage,gpu_count=8,region="eu-north1",
             one_start_per_hour_checked=True,independent_fuse_read_back=True,bounded_idle_setting_verified=True)
window(receipt,r)
print(json.dumps(receipt,indent=2))
PY
now=$(date -u +%s)
(( now <= release ))
sleep "$((release-now))"
(( $(date -u +%s) <= release+2 ))
# A second invocation for the same instance cannot issue a second start.
ledger="/var/lib/muse-six-starts"
mkdir -p "$ledger"
( set -C; echo "$release" > "$ledger/$VM_ID" )
stop_now() {
  rc=$?
  trap - EXIT INT TERM
  bash "$box/provider-stop.sh" "$VM_ID" "$deadline" "$cli" | tee "$CONTROL_DIR/stop.txt"
  stopped=$(date -u +%s)
  python3 -B - "$VM_ID" "$release" "$stopped" "$deadline" "$seal" > "$CONTROL_DIR/stop.json" <<'PY_STOP'
import json,sys
vm,r,s,d,seal=sys.argv[1:]
print(json.dumps(dict(instance_id=vm,start_request_epoch=int(r),stopped_confirmed_epoch=int(s),deadline_epoch=int(d),state="STOPPED",seal=seal)))
PY_STOP
  if (( stopped > deadline )); then exit 3; fi
  exit "$rc"
}
trap stop_now EXIT
trap 'exit 3' INT TERM
"$cli" compute instance start --id "$VM_ID" --retries 1 --async > "$CONTROL_DIR/start-operation.txt"
# Connect to the address reported for this instance ID. The preloaded SSH alias
# supplies the login identity and a separately verified host key.
ip=""
while (( $(date -u +%s) < body )); do
  state_ip=$("$cli" compute instance get --id "$VM_ID" --format json |
    "${fields[@]}" address)
  read -r state ip <<< "$state_ip"
  if [[ ${state^^} == RUNNING && $ip != "-" ]]; then break; fi
  sleep 2
done
[[ ${state^^} == RUNNING && $ip != "-" ]]
ip=$(python3 -c 'import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).ip)' "$ip")
remote=(ssh -o "Hostname=$ip" -o "HostKeyAlias=$GUEST" -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectionAttempts=1 -o ConnectTimeout=4 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$GUEST")
ready=0
while (( $(date -u +%s) < body )); do
  if "${remote[@]}" 'mountpoint -q /mnt/muse6 && test -r /mnt/muse6/models/stage.json'; then ready=1; break; fi
  sleep 2
done
(( ready ))
"${remote[@]}" 'set -C; cat > /mnt/muse6/box6-release.json' < "$CONTROL_DIR/release.json"
"${remote[@]}" "bash /mnt/muse6/repo/serving/m0e_v2i_20261118/E/box6/run.sh $seal /mnt/muse6/models /mnt/muse6/box6-release.json /mnt/muse6/results/m0ee6_20261118_measure" |
  tee "$CONTROL_DIR/guest.txt"
grep -Fxq 'M0E6 VERDICT CAPTURES_DURABLE' "$CONTROL_DIR/guest.txt"

