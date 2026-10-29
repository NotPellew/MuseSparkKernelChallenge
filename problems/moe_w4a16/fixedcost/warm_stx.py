#!/usr/bin/env python3
"""Warm build of stx_c1.py's 4 modules in the OKC_DEBUG + OKC_STX variant (PRMT suffix)."""
import importlib.util
import sys

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("moe_stx_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dbg = ("-DOKC_DEBUG=1", "-DOKC_STX=1")
sfx = ("-DOKC_PRMTSC=1",)
mods = [tuple(mod._main_defines(sfx)) + dbg + sfx] + [tuple(d) + dbg + sfx for d in (mod.TINY_DEFINES, mod.TINY2_DEFINES, mod.MID_DEFINES)]
for m in mods:
    mod._ext(m)
print(f"STX_WARM_OK {path} modules={len(mods)}", flush=True)
