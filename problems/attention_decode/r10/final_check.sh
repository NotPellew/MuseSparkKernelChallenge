#!/usr/bin/env bash
# Local gate of an r10 frozen candidate (run under ONE dev/gpurun): judge tests + scored + nearby (eager + graph),
# judge-like replays (capture once, fresh inputs + reference check every replay) on its WV9 routes and neighbours,
# compute-sanitizer on merge_t. usage: r10/final_check.sh <cand.py> [replays]
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
C=$1
N=${2:-60}
echo "== harness all --graph $C"
$PY harness_ad.py "$C" --set all --graph 2>&1 | grep -E "FAIL|ALL OK|SOME|\[table\]|\[m1\]|\[m2\]"
echo "== stress default nearby x30"
$PY r4/stress_route.py "$C" 30 2>&1 | grep -E "FAIL|ALL OK|SOME"
echo "== stress WV9 routes x$N"
$PY r4/stress_route.py "$C" "$N" \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 64000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625" \
  "batch 32, ctx 96000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges" \
  "batch 16, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft" \
  "batch 32, ctx 25000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent" \
  "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist edges" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 64, spread agentic, q_len 8, dist edges, kv_scale 0.015625" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent" \
  "batch 24, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 40, ctx 50000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 32, ctx 80000, heads tp8, layer sliding, page 64, spread agentic, q_len 8, dist edges, kv_scale 0.015625" \
  "batch 32, ctx 3000, heads tp8, layer sliding, page 1, spread mixed, q_len 5, dist edges" \
  "batch 28, ctx 1500, heads tp8, layer sliding, page 16, q_len 8, dist soft" 2>&1 | grep -E "FAIL|ALL OK|SOME|PASS" | cut -c1-200
echo "== fallback without merge_t (M2 unavailable)"
$PY - "$C" <<'PYEOF' 2>&1 | tail -8
import importlib.util, sys, torch
sys.path.insert(0, ".")
import reference
from harness_ad import parse
s = importlib.util.spec_from_file_location("cand", sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
m._M2["mod"] = None  # as if the combined M2 build had failed (WV9 then built separately)
for sh in ["batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft",
           "batch 24, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft",
           "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent"]:
    d = reference.generate_input(seed=5, **parse(sh))
    c = m._choice(d["config"], d["page_table"].shape)
    out = m.kernel_fn(d); torch.cuda.synchronize()
    ok, msg = reference.check_implementation(d, reference.collect(d, out))
    print("FALLBACK", m._fmt(c), "PASS" if ok else "FAIL", sh, msg.split(" [")[0])
PYEOF
echo "== sanitizer (merge_t)"
for tool in memcheck synccheck racecheck; do
  compute-sanitizer --tool $tool --kernel-name kns=merge_t $PY r10/san_mt.py "$C" 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|done|Error" | head -3
done
echo "== final_check done"
