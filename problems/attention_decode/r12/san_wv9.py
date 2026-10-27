"""compute-sanitizer driver for a frozen r11 candidate's WV9 routes (local emulation build).
mode "normal": the file's own M2 module; mode "syncload": a separate WV9 build with -DWV9_SYNC_LOAD (synchronous copies +
plain mbarrier arrives, so racecheck follows the producer -> consumer order; merges then run as wv_merge in-module).
Each shape: kernel_fn once, reference check. usage: python r11/san_wv9.py <cand.py> <normal|syncload> "<shape>;<shape>" """
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402

mod = H.load_module(sys.argv[1])
shapes = [c for c in sys.argv[3].split(";") if c.strip()]
routes = {}
for si, shape in enumerate(shapes):  # the file's own routes, decided with its normal (M2) build
    d = R.generate_input(seed=7100 + si, **H.parse(shape))
    routes[si] = mod._choice(d["config"], d["page_table"].shape)
    del d
if sys.argv[2] == "syncload":
    from torch.utils.cpp_extension import load_inline
    import hashlib
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    tag = hashlib.sha1((mod._WV9_CU + arch + "sync").encode()).hexdigest()[:12]
    w = load_inline(name=f"ad_wv9s_{tag}", cpp_sources=mod._WV9_DECL, cuda_sources=mod._WV9_CU,
                    functions=["wv9_launch", "wv9_cfgs"], verbose=False,
                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-DWV_EMU", "-DWV9_SYNC_LOAD",
                                       "-lineinfo"])
    mod._WV9["mod"] = w
    mod._WV9["cfgs"] = set(int(x) for x in w.wv9_cfgs())
    print("syncload WV9 build ok; merge_t off:", not mod._mt_ok(), flush=True)
bad = 0
for si, shape in enumerate(shapes):
    kw = H.parse(shape)
    data = R.generate_input(seed=7100 + si, **kw)
    c = routes[si]
    up = mod._r11_up(c[1][1], data) if c[0] == "wv9" and hasattr(mod, "_r11_up") else None
    # syncload: the normal route forced onto the sync-load WV9 module (merges as wv_merge in-module)
    out = mod._run_wv9(data, c[1]) if (sys.argv[2] == "syncload" and c[0] == "wv9") else mod.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = R.check_implementation(data, R.collect(data, out))
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} {mod._fmt(c)} up={up} | {shape} | {msg.split(' [')[0]}", flush=True)
print("done", "ALL OK" if bad == 0 else f"{bad} FAIL", flush=True)
