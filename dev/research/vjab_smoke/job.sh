#!/usr/bin/env bash
# Smoke test of dev/tools/vj_ab.py after the 2026-10-29 order fix (prepare + capture follow the block order, _meta per
# block): a short MoE A/B (default A / B pair) + A/A, then abstat v2.1 must take the order-stratified path.
set -uo pipefail
timeout 1200 python3 -u dev/tools/vj_ab.py run moe --blocks 4 --reps 6 --out /tmp/vjab_smoke.json 2>&1 | grep -E "AB_LOAD|AB_BLOCK_DONE|AB_SHAPE|Error|Traceback" | tail -60
python3 -c "import json; d=json.load(open('/tmp/vjab_smoke.json')); print('META ab', [b.get('_meta') for b in d['blocks']]); print('META aa', [b.get('_meta') for b in d['aa']['blocks']])"
python3 dev/tools/abstat.py /tmp/vjab_smoke.json | head -8
echo VJAB SMOKE DONE
