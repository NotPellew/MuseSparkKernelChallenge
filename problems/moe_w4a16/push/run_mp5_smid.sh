#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p h200/results/kimi_mp5
python3 -u problems/moe_w4a16/push/smid_phase.py | tee h200/results/kimi_mp5/smid.log
