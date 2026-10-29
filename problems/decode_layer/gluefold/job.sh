#!/usr/bin/env bash
# K8 last-arriver proxy. One job, per-arm timeouts. Correctness of arm (c) before any span.
set -uo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p problems/decode_layer/gluefold/results
export PYTHONUNBUFFERED=1
echo "gff job start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
timeout 240 python3 problems/decode_layer/gluefold/run.py check fin || { echo "FAILED check"; exit 1; }
timeout 300 python3 problems/decode_layer/gluefold/run.py spans base || { echo "FAILED spans base"; exit 1; }
timeout 300 python3 problems/decode_layer/gluefold/run.py spans rm || { echo "FAILED spans rm"; exit 1; }
timeout 300 python3 problems/decode_layer/gluefold/run.py spans fin || { echo "FAILED spans fin"; exit 1; }
python3 problems/decode_layer/gluefold/run.py merge || { echo "FAILED merge"; exit 1; }
echo "gff job done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
