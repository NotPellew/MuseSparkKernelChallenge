#!/usr/bin/env python3
"""Serial warm build of a unitready file's MoE modules (WGS main + TINY / TINY2 / MID, PRMT suffix).
  python3 warm_ur.py <cand.py> [debug]    debug: the OKC_DEBUG=1 builds phase_ur.py uses"""
import importlib.util
import sys

path = sys.argv[1]
debug = len(sys.argv) > 2 and sys.argv[2] == "debug"
spec = importlib.util.spec_from_file_location("moe_ur_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dbg = ("-DOKC_DEBUG=1",) if debug else ()
for attr in ("MAIN_DEFINES", "TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
    setattr(mod, attr, tuple(getattr(mod, attr)) + dbg)
sfx = ("-DOKC_PRMTSC=1",)
mods = [tuple(mod._main_defines(sfx)) + sfx] + [tuple(d) + sfx for d in (mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES) if d]
for m in mods:
    mod._ext(m)
print(f"UR_WARM_OK {path} debug={int(debug)} modules={len(mods)}", flush=True)
