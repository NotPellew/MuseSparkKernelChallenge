#!/usr/bin/env bash
# NEWCUDA_6 step 1: dump the judge image's nvcc/ptxas option inventory (CUDA 13.0) for a text diff against local 13.4.
set -u
out="${1:-h200/results/spec/newcuda6/help}"
mkdir -p "$out"
nvcc --version > "$out/version.txt" 2>&1
ptxas --version >> "$out/version.txt" 2>&1
nvcc --help > "$out/nvcc_help.txt" 2>&1
ptxas --help > "$out/ptxas_help.txt" 2>&1
grep -oE '^--[a-z0-9-]+' "$out/ptxas_help.txt" | sort > "$out/ptxas_names.txt"
grep -oE '^--[a-z0-9-]+' "$out/nvcc_help.txt" | sort > "$out/nvcc_names.txt"
cat "$out/version.txt"
wc -l "$out"/*.txt
