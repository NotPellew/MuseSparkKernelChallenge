#!/usr/bin/env python3
"""Build the PINNED XP1 reader (xp1_kernels.cu, unedited) and xp3_vmm.cu into OUT/xp1.so and OUT/xp3_vmm.so (sm_90a), plus tool pins.
usage: python3 xp3_build.py OUT_DIR"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import xp_common as xc  # noqa: E402

out = Path(sys.argv[1])
pins = xc.tool_pins()
b1 = xc.build_so(HERE.parent / "xp1_alu_headroom" / "xp1_kernels.cu", out / "xp1.so", out / "build_xp1.log")
cmd = ["nvcc", "-O3", "-std=c++17", "-gencode", "arch=compute_90a,code=sm_90a", "--shared", "-Xcompiler", "-fPIC", "-ldl",
       "-o", str(out / "xp3_vmm.so"), str(HERE / "xp3_vmm.cu")]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
(out / "build_xp3.log").write_text(f"$ {' '.join(cmd)}\nrc={r.returncode}\n{r.stdout}\n{r.stderr}\n")
if r.returncode:
    raise SystemExit(f"xp3_vmm build failed rc={r.returncode}, see {out / 'build_xp3.log'}")
xc.dump(out / "build_pins.json", {"tools": pins, "xp1": b1, "xp3_so_md5": xc.md5_file(out / "xp3_vmm.so"),
                                  "xp3_src_md5": xc.md5_file(HERE / "xp3_vmm.cu")})
print(f"XP3 BUILD OK xp1_so={b1['so_md5']} xp3_so={xc.md5_file(out / 'xp3_vmm.so')}")
