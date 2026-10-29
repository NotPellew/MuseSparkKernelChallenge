#!/usr/bin/env bash
# Removed-ideal ceiling. K4 skipped at T<=8. No correctness check (outputs are wrong).
set -uo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p problems/decode_layer/b1cons/results
export PYTHONUNBUFFERED=1
echo "b1rm job start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
timeout 300 python3 problems/decode_layer/b1cons/run.py spans base || { echo "FAILED spans base"; exit 1; }
timeout 300 python3 problems/decode_layer/b1cons/run.py spans rm || { echo "FAILED spans rm"; exit 1; }
python3 problems/decode_layer/b1cons/run.py merge || { echo "FAILED merge"; exit 1; }
echo "b1rm job done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
