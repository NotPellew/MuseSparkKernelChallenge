"""compute-sanitizer driver for SL routes of a frozen candidate (local sm_120: SL native, cluster <= 8).
Each item: "<shape>" runs kernel_fn; "<shape>|sl=<ns,pad,nw,ncl,push>" forces _run_sl with that config (e.g. the push +
ncl > 1 full-decode path at a short context). Reference-checked. usage: python r12/san_sl.py <cand.py> "<item>;<item>" """
import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import harness_ad as H  # noqa: E402
import reference as R  # noqa: E402

mod = H.load_module(sys.argv[1])
POS = "  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store\n"
racy = None
bad = 0
for si, item in enumerate([c for c in sys.argv[2].split(";") if c.strip()]):
    pos = item.startswith("pos:")
    if pos:  # POSITIVE CONTROL: the R3 race (no barrier between the cp.async wait and the new-token store); racecheck must flag it
        item = item[4:]
        if racy is None:
            from torch.utils.cpp_extension import load_inline
            import hashlib
            assert mod._SL_CU.count(POS) == 1
            cu = mod._SL_CU.replace(POS, "")
            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            racy = load_inline(name="ad_slracy_" + hashlib.sha1((cu + arch).encode()).hexdigest()[:12], cpp_sources=mod._SL_DECL,
                               cuda_sources=cu, functions=["sl_launch", "sl_clusters"], verbose=False,
                               extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"])
        saved = mod._SL["mod"]
        mod._SL["mod"] = racy
    shape, _, force = item.partition("|")
    kw = H.parse(shape)
    data = R.generate_input(seed=7300 + si, **kw)
    if force:
        sc = tuple(int(x) for x in force.split("=")[1].split(","))
        assert mod._sl_usable(data["config"], data["page_table"].shape, sc), sc
        c = ("sl", sc)
        out = mod._run_sl(data, sc)
    else:
        c = mod._choice(data["config"], data["page_table"].shape)
        out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    if pos:
        mod._SL["mod"] = saved
    ok, msg = R.check_implementation(data, R.collect(data, out))
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}{' (POSITIVE CONTROL build)' if pos else ''} {mod._fmt(c)} | {item} | {msg.split(' [')[0]}", flush=True)
print("done", "ALL OK" if bad == 0 else f"{bad} FAIL", flush=True)
