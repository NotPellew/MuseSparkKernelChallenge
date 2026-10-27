"""Build SL sources (from several candidate files) for sm_90a (CPU only) and dump SASS + resource usage.
usage: OKC_NOLOCK=1 dev/gpurun python r10b/sl_sass.py <outdir> <cand.py>..."""
import ast, os, subprocess, sys, time, hashlib
from torch.utils.cpp_extension import load_inline
outdir = sys.argv[1]
os.makedirs(outdir, exist_ok=True)
for cand in sys.argv[2:]:
    tree = ast.parse(open(cand).read())
    S = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            n = node.targets[0].id
            if n in ("_SL_CU", "_SL_DECL"):
                S[n] = ast.literal_eval(node.value)
    tag = os.path.basename(cand).replace(".py", "")
    h = hashlib.sha1(S["_SL_CU"].encode()).hexdigest()[:8]
    t0 = time.time()
    fns = ["sl_launch", "sl_clusters"]
    m = load_inline(name=f"slx_{h}", cpp_sources=S["_SL_DECL"], cuda_sources=S["_SL_CU"], functions=fns,
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    sass = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-sass", m.__file__], capture_output=True, text=True).stdout
    open(os.path.join(outdir, f"{tag}.sass"), "w").write(sass)
    res = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-res-usage", m.__file__], capture_output=True, text=True).stdout
    open(os.path.join(outdir, f"{tag}.res"), "w").write(res)
    print(tag, h, f"{time.time()-t0:.1f}s", flush=True)
