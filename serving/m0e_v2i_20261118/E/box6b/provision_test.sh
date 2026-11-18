#!/usr/bin/env bash
# Exercise the real provision and partial-create cleanup, using a file-backed provider and no real key material.
set -euo pipefail
umask 077
box=$(realpath "$(dirname "$0")")
work=$(mktemp -d "${DEV_JOB_SCRATCH:?}/sixb-new-resources.XXXXXX")
cp "$box/provision_test.py" "$work/nebius"
chmod +x "$work/nebius"
export PROVISION_PROFILE=dryprovision CONTROL_PROFILE=drycontrol PROJECT=project-fixture TENANT=tenant-fixture SUBNET=subnet-fixture
export NEBIUS="$work/nebius" SSH_KEY="$work/fake"
echo 'ssh-ed25519 ZHVtbXk=' > "$SSH_KEY.pub"
for scenario in clean lost-create-reply; do
    printf '%s\n' '{"disk":{},"pricing-policy":{},"instance":{}}' > "$work/resource-db.json"
    export CONTROL_DIR="$work/$scenario"
    if [[ $scenario == clean ]]; then
        bash "$box/provision.sh"
        bash "$box/provision.sh" --cleanup
    else
        touch "$work/lose-create-reply"
        if bash "$box/provision.sh"; then echo "unexpected create success" >&2; exit 2; fi
    fi
    python3 -B - "$work" "$CONTROL_DIR" <<'PY'
import json,sys
from pathlib import Path
base,d=map(Path,sys.argv[1:])
assert not any(json.loads((base/"resource-db.json").read_text()).values())
ids=json.loads((d/"owned.json").read_text())["ids"]
assert set(ids)=={"instance","pricing_policy","boot_disk","data_disk"} and len(set(ids.values()))==4
assert json.loads((d/"cleanup.json").read_text())["absent"]==ids
assert json.loads((d/"stop.json").read_text())["state"]=="STOPPED" and not (d/"start.dispatched").exists()
PY
    echo "PASS stopped-only provisioning and four-resource cleanup ($scenario)"
done

