"""CPU-only pre-build of the package for a given architecture (cross-build, no GPU needed) and the resource usage of its kernels.
usage: python prebuild.py [--arch 9.0]     (default: the current device's capability)
Prints cuobjdump -res-usage of every kernel (registers, stack, shared memory). The build goes through muse_moe.build (the same flags as the
board file: -O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 ...), so the extension is cached for the later test runs of that arch."""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
if "--arch" in sys.argv:
    os.environ["MUSE_MOE_ARCH"] = sys.argv[sys.argv.index("--arch") + 1]
from muse_moe import build

ext = build.extension()
print("build:", build.info())
if ext is None:
    sys.exit(1)
cuobjdump = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4"), "bin", "cuobjdump")
out = subprocess.run([cuobjdump, "-res-usage", ext.__file__], capture_output=True, text=True, check=True).stdout
names = {}
for m in re.finditer(r"Function (\S+):\s*\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", out):
    d = subprocess.run(["c++filt", m.group(1)], capture_output=True, text=True).stdout.strip()
    print(f"{m.group(2):38s} {d}")
