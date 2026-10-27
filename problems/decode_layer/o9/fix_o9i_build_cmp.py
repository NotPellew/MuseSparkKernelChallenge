import json, os, sys, time, subprocess, re
from torch.utils.cpp_extension import load_inline
a = json.load(open('/tmp/fix_o9i/srcs_o9i.json'))
A = "90a"
G = lambda arch: ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"]
builds = {
 "sep_c1":  dict(cpp=a["_C1_DECL"], cu=a["_C1_CU"], fn=["c1_launch"], fl=G("90")),
 "sep_c1a": dict(cpp=a["_C1_DECL"], cu=a["_C1_CU"], fn=["c1_launch"], fl=G(A)),
 "sep_sl2": dict(cpp=a["_SL2_DECL"], cu=a["_SL2_CU"], fn=["sl_launch","sl_clusters"], fl=G(A)),
 "sep_sl":  dict(cpp=a["_SL_DECL"], cu=a["_SL_CU"], fn=["sl_launch","sl_clusters"], fl=G(A)),
 "sep_wv8": dict(cpp=a["_WV8_DECL"], cu=a["_WV8_CU"], fn=["wv_launch"], fl=G(A)),
 "sep_wv9": dict(cpp=a["_WV9_DECL"], cu=a["_WV9_CU"], fn=["wv9_launch","wv9_cfgs"], fl=G(A)),
 "comb_csl2": dict(cpp=a["_C1_DECL"]+"\n"+a["_SL2_DECL"], cu=a["_C1_CU"]+"\n"+a["_SL2_CU"], fn=["c1_launch","sl_launch","sl_clusters"], fl=G(A)),
 "comb_swv": dict(cpp=a["_SL_DECL"]+"\n"+a["_WV8_DECL"]+"\n"+a["_WV9_DECL"], cu=a["_SL_CU"]+"\n"+a["_WV8_CU"]+"\n"+a["_WV9_CU"], fn=["sl_launch","sl_clusters","wv_launch","wv9_launch","wv9_cfgs"], fl=G(A)),
}
only = sys.argv[1:] or list(builds)
for n in only:
    b = builds[n]
    t0 = time.time()
    m = load_inline(name=f"fx_{n}", cpp_sources=b["cpp"], cuda_sources=b["cu"], functions=b["fn"], extra_cuda_cflags=b["fl"], verbose=False)
    print(n, f"{time.time()-t0:.1f}s", m.__file__, flush=True)
    if n.startswith(("sep_wv9","comb_swv")):
        print("  wv9_cfgs", sorted(int(x) for x in m.wv9_cfgs()))
