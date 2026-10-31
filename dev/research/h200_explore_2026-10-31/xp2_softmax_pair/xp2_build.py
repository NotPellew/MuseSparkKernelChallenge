#!/usr/bin/env python3
"""Build xp2_kernels.cu -> OUT/xp2_minb{N}.so (ONE arch, default sm_90a) and write tool pins.
usage: python3 xp2_build.py OUT_DIR MINB [ARCH]      MINB 2 = timed build, 1 = natural-register static build."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp2_util as xu  # noqa: E402

out, minb = Path(sys.argv[1]), int(sys.argv[2])
arch = sys.argv[3] if len(sys.argv) > 3 else "sm_90a"
pins = xu.tool_pins()
b = xu.build_so(HERE / "xp2_kernels.cu", out / f"xp2_minb{minb}.so", out / f"build_minb{minb}.log", minb, arch)
xu.dump(out / f"build_pins_minb{minb}.json", {"tools": pins, "build": b})
print(f"XP2 BUILD OK minb={minb} {arch} {b['seconds']}s so_md5={b['so_md5']} nvcc={pins.get('nvcc', '')[-60:]!r}")
