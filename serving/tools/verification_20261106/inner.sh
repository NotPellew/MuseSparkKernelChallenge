#!/usr/bin/env bash
# Judge image, verification only (not stage 2b: forced Triton fused ops, smaller pools, RTX 5070 Ti).
set -u
export MODEL=/tiny PY=python3 SGLANG_FORCE_FUSED_OP_BACKEND=triton
PKG=$(python3 -c 'import sglang,os;print(os.path.dirname(sglang.__file__))')
if [ "$ARM" = patched ]; then
  mkdir -p /tmp/ov/python; cp -r "$PKG" /tmp/ov/python/sglang
  ( cd /tmp/ov && git init -q . 2>/dev/null; git apply --whitespace=error-all /patch.diff ); echo "git apply rc=$?"
  export PYTHONPATH=/tmp/ov/python
fi
bash /work/serving/tools/tiny_muse/launch_tiny.sh --cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.6 --hicache-ratio 0.2 > /out/server.log 2>&1 &
srv=$!
healthy=0; t0=$(date +%s)
for i in $(seq 1 420); do
  if curl -sf http://127.0.0.1:30000/health_generate >/dev/null 2>&1; then healthy=1; echo "healthy after $(( $(date +%s)-t0 )) s"; break; fi
  kill -0 $srv 2>/dev/null || { echo "server died after $(( $(date +%s)-t0 )) s"; break; }
  sleep 2
done
if [ $healthy = 1 ]; then
  python3 -I /work/serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --timeout 300 --save-ids /out/ids_c1.json | tail -5; echo "client c=1 rc=${PIPESTATUS[0]}"
  python3 -I /work/serving/tools/tiny_muse/client.py --concurrency 4 --turns 3 --timeout 300 --save-ids /out/ids_c4.json | tail -2; echo "client c=4 rc=${PIPESTATUS[0]}"
  if [ "${KILLTEST:-0}" = 1 ]; then
    python3 -I /work/serving/tools/tiny_muse/client.py --concurrency 1 --turns 40 --timeout 60 > /out/kill_client.log 2>&1 &
    c=$!; sleep 8; pkill -9 -f 'sglang' ; wait $c; echo "client during server kill rc=$?"; tail -2 /out/kill_client.log
  fi
fi
kill $srv 2>/dev/null; wait $srv 2>/dev/null
grep -E '\[fast-moe\]' /out/server.log | cut -c1-200
