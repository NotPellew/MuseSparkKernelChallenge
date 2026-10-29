#!/usr/bin/env python3
"""Warm build of finx_c1b.py's two WGS stamp modules (OKC_DEBUG + OKC_STX, PRMT suffix; base and -DOKC_TWPF=1), with
the exact define tuples finx_run.py asks for (MAIN_DEFINES + debug, then the suffix, then the arm).
  python3 problems/moe_w4a16/holes/warm_finx.py problems/moe_w4a16/holes/finx_c1b.py"""
import importlib.util
import sys

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("moe_finx_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
dbg = ("-DOKC_DEBUG=1", "-DOKC_STX=1")
sfx = ("-DOKC_PRMTSC=1",)
mods = [tuple(mod.MAIN_DEFINES) + dbg + sfx + extra for extra in ((), ("-DOKC_TWPF=1",))]
for m in mods:
    mod._ext(m)
print(f"FINX_WARM_OK {path} modules={len(mods)}", flush=True)
