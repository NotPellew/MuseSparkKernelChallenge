#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p problems/moe_w4a16/push/results
python3 -u problems/moe_w4a16/push/smid_phase.py | tee problems/moe_w4a16/push/results/mp5_smid.log
