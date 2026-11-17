import subprocess
from sglang.kernels.jit.utils.arch import override_jit_cuda_arch
from sglang.kernels.ops.communication.muse_spark_all_gather import _jit_module
print(subprocess.check_output(["nvcc", "--version"], text=True), flush=True)
with override_jit_cuda_arch(9, 0, "a"):
    for n in (4096, 8192):
        for world in (4, 8):
            mod = _jit_module(n, world)
            print(f"COMPILE PASS sm90a n={n} world={world} module={mod}", flush=True)
