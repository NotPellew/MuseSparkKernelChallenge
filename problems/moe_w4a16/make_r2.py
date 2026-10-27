"""Assemble a self-contained candidate: header + CUDA source module + driver (+ optional lab + overrides).
usage: python make_r2.py <out.py> [--src moe_cuda_src_r2.py] [--drv driver_r2.py] [--lab lab_moe.py] [NAME=VALUE ...]"""
import sys
args = sys.argv[1:]
out = args.pop(0)
srcf, drvf, labf, labexps = "moe_cuda_src_r2.py", "driver_r2.py", None, None
extra = []
posts = []
while args:
    a = args.pop(0)
    if a == "--src":
        srcf = args.pop(0)
    elif a == "--drv":
        drvf = args.pop(0)
    elif a == "--lab":
        labf = args.pop(0)
    elif a == "--post":
        posts.append(args.pop(0))
    elif a == "--labexps":
        labexps = args.pop(0).split(",")
    else:
        extra.append(a)  # lines like NAME=VALUE appended after the driver (e.g. TUNE=True)
src = open(srcf).read()
drv = open(drvf).read()
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200: three CUDA kernels (route+gemm1+SwiGLU, route+gemm2, norm+combine).\n\n'
       'See the CUDA source docstring below for the layout; prepare() repacks the 32 local experts losslessly,\n'
       'self-tests against an fp32 torch path and falls back to it if anything is unavailable."""\n')
body = src.split('"""', 2)[2]  # drop the module docstring
with open(out, "w") as f:
    f.write(hdr + body + drv)
    for e in extra:
        f.write(f"\n{e}\n")
    for pf in posts:
        f.write("\n" + open(pf).read())
    if labf:
        f.write(open(labf).read())
        if labexps:
            f.write(f"\nLAB_EXPS = {tuple(labexps)!r}\n")
print("wrote", out)
