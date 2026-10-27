"""Assemble a lab file: header + moe_cuda_src_r16 body + driver_r14 + r15b..r15e posts + the given r16 posts.
usage: python r16/make_lab.py <out.py> <post> [<post> ...]   (from problems/moe_w4a16)"""
import sys
out, posts = sys.argv[1], sys.argv[2:]
srcf = "moe_cuda_src_r17x.py"
if posts and posts[0] == "--q":
    srcf, posts = "moe_cuda_src_r16q.py", posts[1:]
hdr = ('# okc: problem=muse_moe_w4a16\n'
       '"""Fused W4A16 NVFP4 MoE for H200: three CUDA kernels (route+gemm1+SwiGLU, route+gemm2, norm+combine).\n\n'
       'See the CUDA source docstring below for the layout; prepare() repacks the 32 local experts losslessly,\n'
       'self-tests against an fp32 torch path and falls back to it if anything is unavailable."""\n')
body = open(srcf).read().split('"""', 2)[2]
s = hdr + body + open("driver_r14.py").read() + "\n"
for p in ["r15/r15b_post.py", "r15/r15c_post.py", "r15/r15d_post.py", "r15/r15e_post.py", "r15/r15_labstream_post.py"] + posts:
    s += open(p).read()
open(out, "w").write(s)
print("wrote", out, len(s))
