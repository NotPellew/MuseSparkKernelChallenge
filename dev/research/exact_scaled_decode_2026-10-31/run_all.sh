#!/usr/bin/env bash
# Reproduces every receipt of this directory. CPU only (no GPU, no H200, no okc, no git). The compile step takes one global nvcc slot.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../../../.venv/bin/python"
cd "$HERE"
"$PY" -I extract_arith.py
"$PY" -I prove_current.py       > receipts/prove_current.log 2>&1
"$PY" -I seq_b.py               > receipts/seq_b.log 2>&1
"$PY" -I make_ledger.py
./compile_ledger.sh             > receipts/compile_ledger.log 2>&1
"$PY" -I sass_hist.py           > receipts/sass_hist.log 2>&1
tail -n 3 receipts/prove_current.log receipts/seq_b.log receipts/sass_hist.log
