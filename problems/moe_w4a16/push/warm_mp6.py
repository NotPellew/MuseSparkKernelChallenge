#!/usr/bin/env python3
import concurrent.futures
import importlib.util
import sys

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("moe_push_mp6_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sfx = ("-DOKC_PRMTSC=1",)
mods = [tuple(mod._main_defines(sfx)) + sfx, tuple(mod.MP6_DEFINES) + sfx]
for defs in (mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES):
    if defs:
        mods.append(tuple(defs) + sfx)
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    list(pool.map(mod._ext, mods))
print(f"MP6_WARM_OK {path} modules={len(mods)}", flush=True)
