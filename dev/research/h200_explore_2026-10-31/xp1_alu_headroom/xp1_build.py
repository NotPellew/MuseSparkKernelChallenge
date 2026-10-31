#!/usr/bin/env python3
"""Build xp1_kernels.cu -> OUT/xp1.so (sm_90a only) and write tool pins. usage: python3 xp1_build.py OUT_DIR"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import xp_common as xc  # noqa: E402

out = Path(sys.argv[1])
pins = xc.tool_pins()
b = xc.build_so(HERE / "xp1_kernels.cu", out / "xp1.so", out / "build.log")
xc.dump(out / "build_pins.json", {"tools": pins, "build": b})
print(f"XP1 BUILD OK {b['seconds']}s so_md5={b['so_md5']} nvcc={pins.get('nvcc', '')[-60:]!r}")
