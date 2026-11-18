#!/usr/bin/env bash
# Stage the precise public image and sealed patches on CPU, without a VM.
set -euo pipefail
scratch=${DEV_JOB_SCRATCH:?}
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
work=$(mktemp -d "$scratch/box-setup.XXXXXXXX")
mkdir "$work/tmp"
docker run --rm --read-only --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 \
    --memory=8g --memory-swap=8g --user "$(id -u):$(id -g)" \
    -v "$PWD:/repo:ro" -v "$work:/work" -w /repo -e B_WORK=/work -e TMPDIR=/work/tmp \
    -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /usr/bin/nice "$image" \
    -n 19 python3 -B /repo/serving/m0e_v2i_20261118/B/box/setup.py
