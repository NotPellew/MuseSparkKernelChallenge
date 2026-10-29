#!/usr/bin/env python3
"""Judge-image warm of one sweep candidate. localwarm.sh passes the path as argv[1]."""
import concurrent.futures
import importlib.util
import sys

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("moe_sweep_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sfx = ("-DOKC_PRMTSC=1",)
mods = [tuple(mod._main_defines(sfx)) + sfx]
for defs in (mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES):
    if defs:
        mods.append(tuple(defs) + sfx)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(mod._ext, mods))
print(f"SWEEP_WARM_OK {path} modules={len(mods)}", flush=True)
