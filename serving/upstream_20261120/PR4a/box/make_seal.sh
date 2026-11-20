#!/usr/bin/env bash
# Run once after staging and review edits. A changed release gets a new seal.
set -Eeuo pipefail
box=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd "$box/../../../.." && pwd -P)
source "$box/config.sh"
cd "$repo"
box_files=(
    README.md config.sh container.sh external_stop.sh host_entry.sh local_checks.py local_score_check.py
    make_seal.sh queue.template queue_guard.sh release.py request.spec requirements.txt
    seal_check.sh stage.sh unpack.sh
    stage/sglang.pack stage/shallow
)
paths=()
for name in "${box_files[@]}"; do paths+=("$box_rel/$name"); done
for name in MD5SUMS PREREG.md bench.py parity.py pins.sh run.sh score.py; do
    paths+=("$packet_rel/$name")
done
paths+=("$box_rel"/stage/wheels/*.whl
    serving/m0e_v2i_20261118/G/patch.diff
    dev/research/timing_table/tools/p4_validity.py)
md5sum -- "${paths[@]}" > "$box/SEALED.md5"
seal=$(md5sum "$box/SEALED.md5")
seal=${seal%% *}
sed "s/@SEAL@/$seal/g" "$box/queue.template" > "$box/queue.txt"
printf 'SEAL %s\n' "$seal"
