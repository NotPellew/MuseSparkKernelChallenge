#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
python3 -u problems/moe_w4a16/chunked/phase_spread.py
