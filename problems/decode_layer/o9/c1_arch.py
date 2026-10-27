import os, sys, time, tempfile
os.environ["TORCH_EXTENSIONS_DIR"] = tempfile.mkdtemp(prefix="o9i_c1_")
from torch.utils.cpp_extension import load_inline
s = open(sys.argv[1]).read()
def blk(name):
    i = s.index(name + " = r")
    q = s[i + len(name) + 4:i + len(name) + 7]
    j = s.index(q, i + len(name) + 7)
    return s[i + len(name) + 7:j]
def decl(name):
    ns = {}
    i = s.index(name + " = ")
    j = s.index("\n_", i + 5)
    exec(s[i:j], ns)
    return ns[name]
c1, sl2 = blk("_C1_CU"), blk("_SL2_CU")
dc1, dsl2 = decl("_C1_DECL"), decl("_SL2_DECL")
for name, cpp, cu, fns, arch in (("t_c1_90", dc1, c1, ["c1_launch"], "90"), ("t_c1_90a", dc1, c1, ["c1_launch"], "90a"),
                                  ("t_sl2", dsl2, sl2, ["sl_launch", "sl_clusters"], "90a"),
                                  ("t_c1sl2", dc1 + "\n" + dsl2, c1 + "\n" + sl2, ["c1_launch", "sl_launch", "sl_clusters"], "90a")):
    t0 = time.time()
    load_inline(name=name, cpp_sources=cpp, cuda_sources=cu, functions=fns,
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    print(name, round(time.time() - t0, 1), flush=True)
print(os.environ["TORCH_EXTENSIONS_DIR"])
