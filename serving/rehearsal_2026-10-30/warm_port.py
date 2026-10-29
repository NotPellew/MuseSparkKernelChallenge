#!/usr/bin/env python3
"""Serial warm build of the SGLang MoE port's extensions (judge image, via dev/tools/localwarm.sh).

  bash dev/tools/localwarm.sh serving/rehearsal_2026-10-30/warm_port.py \
       serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py [split|wgs]

Builds exactly the modules prepare_layer() builds for the layout (PRMT suffix: real weights pass sf_fast), so the
box's /okc_cache/torch_ext holds them before the server starts. The server must run with TORCH_CUDA_ARCH_LIST=9.0a
(localwarm's value), or torch hashes different flags and rebuilds.
"""
import importlib.util
import sys
import time

path = sys.argv[1]
layout = sys.argv[2] if len(sys.argv) > 2 else "split"
spec = importlib.util.spec_from_file_location("msfm_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mods = mod._modules_for(layout, ("-DOKC_PRMTSC=1",))
t0 = time.time()
for m in mods:
    mod._ext(m)
print(f"PORT_WARM_OK {path} layout={layout} modules={len(mods)} {time.time() - t0:.0f}s", flush=True)
