#!/usr/bin/env bash
# Inside the judge image (lmsysorg/sglang@sha256:f832b5c3...), RTX 5070 Ti, local rehearsal only (not stage 2b evidence).
# env: ARM=stock|patched  LOCAL_ARGS="..." (LOCAL-ONLY overrides, appended after the launcher's args)
#      LOCAL_ENV="K=V ..." (LOCAL-ONLY env)  DFLASH=0|1  CLIENT=1|0  HOST_UID / HOST_GID (chown of /out at the end)
# mounts: /work (repo, ro), /tiny (model, ro), /out (this arm's results), /root/.cache (warm caches), /patch.diff (ro)
set -u
export MODEL=/tiny PY=python3 HF_HUB_OFFLINE=1
for kv in ${LOCAL_ENV:-}; do export "$kv"; done
T=/work/serving/tools/tiny_muse_297e54fd
PKG=$(env -u PYTHONPATH python3 -c 'import os, sglang; print(os.path.dirname(os.path.realpath(sglang.__file__)))')
echo "image package: $PKG" | tee /out/pkg.txt
md5sum "$T/launch_tiny.sh" /work/serving/tools/tiny_muse/client.py | tee /out/tools_md5.txt
if [ "$ARM" = patched ]; then
  mkdir -p /tmp/ov/python && cp -r "$PKG" /tmp/ov/python/sglang
  ( cd /tmp/ov && git init -q . && git apply --whitespace=error-all /patch.diff ); echo "git apply rc=$?" | tee /out/apply.txt
  export PYTHONPATH=/tmp/ov/python
  python3 - <<'EOF' | tee /out/overlay_proof.txt
import importlib, sglang
m = importlib.import_module("sglang.srt.layers.muse_spark.muse_spark_fp4_moe")
n = importlib.import_module("sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe")
w = importlib.import_module("sglang.srt.layers.moe.muse_spark_wgs.admission")
print("sglang", sglang.__file__)
print("fp4_moe", m.__file__, "num_marlin_layers" in vars(m.MuseSpark1xFp4Experts))
print("nvfp4_moe", n.__file__, hasattr(n, "_fast_moe_may_run"), "fast_moe_may_run() =", n._fast_moe_may_run())
print("admission", w.__file__)
EOF
fi
nvidia-smi --query-gpu=name,compute_cap,memory.used,memory.total --format=csv,noheader | tee /out/gpu_before.txt
t0=$(date +%s)
DFLASH=${DFLASH:-0} bash "$T/launch_tiny.sh" ${LOCAL_ARGS:-} > /out/server.log 2>&1 &
srv=$!
healthy=0
for i in $(seq 1 450); do
  if curl -sf http://127.0.0.1:30000/health_generate >/dev/null 2>&1; then healthy=1; echo "healthy after $(( $(date +%s)-t0 )) s"; break; fi
  kill -0 $srv 2>/dev/null || { echo "server died after $(( $(date +%s)-t0 )) s"; break; }
  sleep 2
done
echo "healthy=$healthy" > /out/healthy.txt
peak() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
if [ $healthy = 1 ]; then
  echo "gpu_used_mib_after_start=$(peak)" | tee -a /out/gpu_before.txt
  if [ "${CLIENT:-1}" = 1 ]; then
    python3 -I /work/serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --timeout 300 --save-ids /out/ids_c1.json > /out/client_c1.log 2>&1
    echo "client c=1 rc=$?" | tee /out/client_c1.rc; tail -4 /out/client_c1.log
    python3 -I /work/serving/tools/tiny_muse/client.py --concurrency 4 --turns 3 --timeout 300 --save-ids /out/ids_c4.json > /out/client_c4.log 2>&1
    echo "client c=4 rc=$?" | tee /out/client_c4.rc; tail -1 /out/client_c4.log
  fi
  echo "gpu_used_mib_after_clients=$(peak)" | tee -a /out/gpu_before.txt
fi
kill $srv 2>/dev/null; wait $srv 2>/dev/null
grep -E '\[fast-moe\]' /out/server.log | cut -c1-240 > /out/fast_moe_lines.txt; echo "fast-moe lines: $(wc -l < /out/fast_moe_lines.txt)"
chown -R "${HOST_UID:-0}:${HOST_GID:-0}" /out 2>/dev/null
exit 0
