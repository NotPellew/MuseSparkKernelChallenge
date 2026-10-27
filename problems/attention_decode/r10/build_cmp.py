"""Build the r10 candidate's CUDA sources for sm_90a (CPU only: compile + import, no kernel runs), separately (as
cand_r9_frozen_b.py does) and combined (M1 = C1 + SL + WV, M2 = WV8 + WV9 + merge_t), then dump SASS for comparison.
usage: OKC_NOLOCK=1 dev/gpurun python r10/build_cmp.py <cand.py> <outdir> [names...]"""
import ast
import os
import subprocess
import sys
import time

from torch.utils.cpp_extension import load_inline

cand, outdir = sys.argv[1:3]
only = sys.argv[3:]
os.makedirs(outdir, exist_ok=True)
tree = ast.parse(open(cand).read())
S = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        n = node.targets[0].id
        if n.endswith("_CU") or n.endswith("_DECL"):
            try:
                S[n] = ast.literal_eval(node.value)
            except Exception:  # noqa: BLE001
                pass
G = lambda a: ["-O3", f"-gencode=arch=compute_{a},code=sm_{a}"]  # noqa: E731
B = {
    "sep_c1": (S["_C1_DECL"], S["_C1_CU"], ["c1_launch"], G("90")),
    "sep_c1a": (S["_C1_DECL"], S["_C1_CU"], ["c1_launch"], G("90a")),
    "sep_sl": (S["_SL_DECL"], S["_SL_CU"], ["sl_launch", "sl_clusters"], G("90a")),
    "sep_wv": (S["_WV_DECL"], S["_WV_CU"], ["wv_launch"], G("90a")),
    "sep_wv8": (S["_WV8_DECL"], S["_WV8_CU"], ["wv_launch"], G("90a")),
    "sep_wv9": (S["_WV9_DECL"], S["_WV9_CU"], ["wv9_launch", "wv9_cfgs"], G("90a")),
    "comb_m1": (S["_C1_DECL"] + "\n" + S["_SL_DECL"] + "\n" + S["_WV_DECL"],
                S["_C1_CU"] + "\n" + S["_SL_CU"] + "\n" + S["_WV_CU"],
                ["c1_launch", "sl_launch", "sl_clusters", "wv_launch"], G("90a")),
}
if "_MT_CU" in S:
    B["comb_m2"] = (S["_WV8_DECL"] + "\n" + S["_WV9_DECL"] + "\n" + S["_MT_DECL"],
                    S["_WV8_CU"] + "\n" + S["_WV9_CU"] + "\n" + S["_MT_CU"],
                    ["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch"], G("90a"))
for n in (only or list(B)):
    cpp, cu, fn, fl = B[n]
    t0 = time.time()
    m = load_inline(name=f"r10x_{n}", cpp_sources=cpp, cuda_sources=cu, functions=fn, extra_cuda_cflags=fl,
                    verbose=False)
    dt = time.time() - t0
    sass = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-sass", m.__file__], capture_output=True, text=True).stdout
    open(os.path.join(outdir, f"{n}.sass"), "w").write(sass)
    res = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-res-usage", m.__file__], capture_output=True,
                         text=True).stdout
    open(os.path.join(outdir, f"{n}.res"), "w").write(res)
    print(n, f"{dt:.1f}s", m.__file__, flush=True)
