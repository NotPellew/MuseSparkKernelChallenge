#!/usr/bin/env bash
set -euo pipefail
box=$(realpath "$(dirname "$0")")
repo=$(realpath "$box/../../../..")
work=$(mktemp -d "${DEV_JOB_SCRATCH:?}/six-provider.XXXXXXXX")
bash "$box/run.sh" "$1" --check >/dev/null
mkdir "$work/repo"
(cd "$repo" && (awk '{print $2}' "$box/SEALED.md5"; echo "serving/m0e_v2i_20261118/E/box6/SEALED.md5") |
    tar -cf - -T -) | tar -C "$work/repo" -xf -
# One isolated overlay, with ordinary CPU resources and fake CLI binaries only.
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
docker run --rm --pull=never --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=1g --memory-swap=1g \
  -v "$work/repo:/repo:ro" -v "$work:/work" -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /usr/bin/nice "$image" -n 19 ionice -c3 bash -euc '
    cd /repo/serving/m0e_v2i_20261118/E/box6
    mkdir -p /work/bin /etc/systemd/system
    for name in nebius systemctl ssh; do
      { echo "#!/usr/bin/env python3"; cat provider_test.py; } > "/work/bin/$name"
      chmod +x "/work/bin/$name"
    done
    export PATH="/work/bin:$PATH" PROJECT=project VM_ID=fixture POLICY_ID=policy GUEST=six
    export HOUR_AND_IDLE_CHECKED=yes STAGE_SHA256=$(python3 -c "print(chr(97)*64)") CONTROL_DIR=/work/run
    echo STOPPED > /work/state
    bash operator.sh "$1" >/work/log
    test "$(cat /work/state)" = STOPPED
    cmp /work/guest-receipt /work/run/release.json
    python3 -B - "$1" <<PY
import json,sys
from pathlib import Path
from score import check_stop
out=Path("/work/run"); row=check_stop(out,out,sys.argv[1])
assert row["node_seconds_upper_bound"] <= 35*60 and row["usd_gpu_compute_upper_bound"] <= 10
assert json.loads((out/"stop.json").read_text())["state"]=="STOPPED"
PY
    echo "PASS fake provider: read-back before one start, bounded quote, guest receipt, provider STOPPED"
  ' bash "$1"

