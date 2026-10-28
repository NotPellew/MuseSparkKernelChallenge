#!/usr/bin/env bash
# Only if the all-sliding flag experiment wins on small grids and loses elsewhere:
# build a small-grid dispatch from that MEASURED finding, then rerun full qualification.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
made=$(python3 - <<'PY'
import json
import sys
from pathlib import Path
sys.path.insert(0, 'problems/attention_decode/sliding')
from qualify import measured
root=Path('problems/attention_decode/sliding')
p=root/'results/ab_ready/verdict.json'
if not p.exists():raise SystemExit(0)
r=measured('ready')
# An all-shape win already has its gate; do not duplicate it.
if r['verdict']=='REAL WIN' and not r['regressions']:raise SystemExit(0)
lengths=[]
for shape,v in r['shapes'].items():
 if shape.startswith('batch 1, ') and v['verdict']=='REAL WIN':lengths.append(8 if 'q_len 8' in shape else 1)
if not lengths:raise SystemExit(0)
s=(root/'cand_ready.py').read_text()
anchor='    if data["config"]["window"]:\n'
assert s.count(anchor)==1
condition=f'''    # MEASURED small-grid specialization from results/ab_ready; nearby gate required.
    # Few request/KV pairs: avoids applying a latency optimization to the streaming grids.
    cfg=data["config"]
    if cfg["window"] and cfg["q_len"] in {tuple(sorted(lengths))!r} and cfg["batch"]*(cfg["num_kv_heads"]//2) < 8:
'''
s=s.replace(anchor,condition,1)
s=s.replace('# NotPellew sliding lab ready,', '# NotPellew sliding lab small_ready,',1)
(root/'cand_small_ready.py').write_text(s)
(root/'results/small_ready_selection.json').write_text(json.dumps({'source':'ab_ready/verdict.json','q_lens':lengths,'rule':'window and request/KV pairs < 8','status':'UNTESTED specialization derived from measured block evidence'},indent=1))
print('small_ready')
PY
)
if [[ -z "$made" ]]; then echo SMALL_READY_NO_QUALIFIED_SMALL_GRID; exit 0; fi
file="$lane/cand_small_ready.py"
python3 "$lane/ab.py" run "$file" --nearby --blocks 5 --reps 24 --outdir "$lane/results/full_small_ready"
python3 "$lane/qualify.py" full small_ready
mkdir -p "$lane/results/gate_small_ready"
python3 "$lane/gate.py" "$file" --mode reference > "$lane/results/gate_small_ready/reference.log" 2>&1
python3 "$lane/gate.py" "$file" --mode soak --reps 2000 > "$lane/results/gate_small_ready/soak.log" 2>&1
compute-sanitizer --tool synccheck --error-exitcode 42 --print-limit 30 python3 "$lane/gate.py" "$file" --mode san > "$lane/results/gate_small_ready/synccheck.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 43 --print-limit 30 python3 "$lane/gate.py" "$file" --mode san > "$lane/results/gate_small_ready/memcheck.log" 2>&1
echo SMALL_READY_GATES_DONE
md5sum "$file"
