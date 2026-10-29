#!/usr/bin/env python3
"""Serial warm build of the probe's 5 WGS arms (PRMT suffix). python3 warm_probe.py [probe_h5.py]"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_h5.py")
spec = importlib.util.spec_from_file_location("moe_probe_warm", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from probe_common import ARMS  # noqa: E402

for arm, defs in ARMS.items():
    mod._ext(tuple(mod.MAIN_DEFINES) + defs + ("-DOKC_PRMTSC=1",))
print(f"PRB_WARM_OK {path} arms={len(ARMS)}", flush=True)
