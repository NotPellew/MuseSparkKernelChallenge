"""Assemble a self-contained candidate: header + CUDA source module + driver (+ optional overrides)."""
import sys
out = sys.argv[1]
extra = sys.argv[2:]  # lines like NAME=VALUE appended after the driver (e.g. TUNE=True)
src = open("moe_cuda_src.py").read()
drv = open("driver_part.py").read()
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200: three CUDA kernels (route+gemm1+SwiGLU, route+gemm2, norm+combine).\n\n'
       'See the CUDA source docstring below for the layout; prepare() repacks the 32 local experts losslessly,\n'
       'self-tests against an fp32 torch path and falls back to it if anything is unavailable."""\n')
body = src.split('"""', 2)[2]  # drop the module docstring
with open(out, "w") as f:
    f.write(hdr + body + drv)
    for e in extra:
        f.write(f"\n{e}\n")
print("wrote", out)
