"""Compile-time comparison (CPU only): separate vs merged load_inline builds of the decode layer's WV8/WV9/SL sources
for sm_90a, in a fresh TORCH_EXTENSIONS_DIR."""
import os, sys, time, tempfile
os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="o9i_ext_")
import importlib.util
from torch.utils.cpp_extension import load_inline
path = sys.argv[1]
s = open(path).read()
def blk(name):
    i = s.index(name + " = r")
    q = s[i + len(name) + 4:i + len(name) + 7]
    j = s.index(q, i + len(name) + 7)
    return s[i + len(name) + 7:j]
def decl(name):
    ns = {}
    i = s.index(name + " = (")
    j = s.index("\n_", i + 5)
    exec(s[i:j], ns)
    return ns[name]
wv8, wv9, slv1 = blk("_WV8_CU"), blk("_WV9_CU"), blk("_SL_CU")
d8, d9, dsl = decl("_WV8_DECL"), decl("_WV9_DECL"), decl("_SL_DECL")
flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
def build(name, cpp, cu, fns):
    t0 = time.time()
    load_inline(name=name, cpp_sources=cpp, cuda_sources=cu, functions=fns, extra_cuda_cflags=flags, verbose=False)
    return time.time() - t0
mode = sys.argv[2]
if mode == "sep":
    print("wv8", round(build("t_wv8", d8, wv8, ["wv_launch"]), 1))
    print("wv9", round(build("t_wv9", d9, wv9, ["wv9_launch", "wv9_cfgs"]), 1))
    print("sl", round(build("t_sl", dsl, slv1, ["sl_launch", "sl_clusters"]), 1))
elif mode == "m89":
    print("wv8+wv9", round(build("t_wv89", d8 + "\n" + d9, wv8 + "\n" + wv9, ["wv_launch", "wv9_launch", "wv9_cfgs"]), 1))
elif mode == "m89sl":
    print("sl+wv8+wv9", round(build("t_slwv89", dsl + "\n" + d8 + "\n" + d9, slv1 + "\n" + wv8 + "\n" + wv9,
                                    ["sl_launch", "sl_clusters", "wv_launch", "wv9_launch", "wv9_cfgs"]), 1))
print("ext dir", os.environ["TORCH_EXTENSIONS_DIR"])
