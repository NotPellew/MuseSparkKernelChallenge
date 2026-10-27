"""compute-sanitizer driver for the r12 SL decode PIPE kernel (lab-2 file helpers; local sm_120, SL native).
mode normal: the lab module as built (cp.async + cp.async.mbarrier.arrive); syncload: the same source with -DSL_SYNC_LOAD
(synchronous copies + plain mbarrier arrives: racecheck follows the producer -> consumer order); racy: syncload with the
consumer's new-token-barrier wait REMOVED (POSITIVE CONTROL: racecheck must report hazards). Items "<shape>|ns,pad,nw,ncl,push,pipe".
usage: python r12/san_pipe.py <lab2.py> <normal|syncload|racy> "<item>;<item>" """
import hashlib
import importlib.util
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from labload import load_lab  # noqa: E402

m = load_lab(sys.argv[1])  # without the lab's import-time auto-run (sm_90)
mode = sys.argv[2]
if mode == "normal":
    assert m._l12b_module() is not None, m._L12B["err"]
else:
    from torch.utils.cpp_extension import load_inline
    cu, decl = m._l12b_sources()
    if mode == "racy":
        # the new-token barrier wait (in the sync-load build the tile copies finish before the q __syncthreads, so only the
        # new-token row's st.shared -> consumer ldmatrix order rests on a barrier racecheck can see)
        w = "          mbar_wait_cta0(ntbar);\n"
        assert cu.count(w) == 2
        cu = cu.replace(w, "")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    m._L12B["mod"] = load_inline(name=f"ad_l12b_{mode}_" + hashlib.sha1((cu + arch).encode()).hexdigest()[:12],
                                 cpp_sources=decl, cuda_sources=cu,
                                 functions=["sl12_launch", "sl12_clusters", "sl12_prof_set", "sl12p_launch", "sl12p_clusters",
                                            "sl12p_prof_set"], verbose=False,
                                 extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DSL_SYNC_LOAD", "-lineinfo"])
    print(f"{mode} build ok", flush=True)
bad = 0
for si, item in enumerate([c for c in sys.argv[3].split(";") if c.strip()]):
    shape, _, sc = item.partition("|")
    sc = tuple(int(x) for x in sc.split(","))
    data = R.generate_input(seed=7500 + si, **H.parse(shape))
    out = m._run_sl12(data, sc)
    torch.cuda.synchronize()
    ok, msg = R.check_implementation(data, R.collect(data, out))
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {mode} sc={sc} | {shape} | {msg.split(' [')[0]}", flush=True)
print("done", "ALL OK" if bad == 0 else f"{bad} FAIL", flush=True)
