#!/usr/bin/env bash
# CPU lane: compile/initialize modules, never call kernel_fn or launch GPU work.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
python3 - <<'PY'
import importlib.util
from pathlib import Path
root=Path('problems/attention_decode/sliding')
for n in ('base','ring4','ring6','ready','last','fin4','gatepre','dist8','dist8s','st4','st6'):
 s=importlib.util.spec_from_file_location(n,root/f'cand_{n}.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 m._module()
 if hasattr(m,'_sliding_module'):m._sliding_module()
 print('BUILD_OK',n,flush=True)
PY
