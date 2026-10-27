"""Simulated prepare time of a candidate's _init under slow nodes and LATE build failures (CPU only: fake clock, fake
load_inline that charges each build its judge slow-node time x factor and then succeeds or raises).
usage: CUDA_VISIBLE_DEVICES= python r10/sim_prepare.py <cand.py>"""
import importlib.util
import sys
import types

import torch
import torch.utils.cpp_extension as cpp

s = importlib.util.spec_from_file_location("cand", sys.argv[1])
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
# judge slow-node build times (s): R10-2 / F-d logs (m1 49.1, m2 38.0-38.4), c94d30f8 (c1 45.3, sl 38.7, wv 37.1, wv8 36.6,
# wv9 37.0; + the TU instantiation ~3 s)
import os
T = {"ad_m1_": 49.1 + float(os.environ.get("DSW", 0)), "ad_m2_": 38.4 + float(os.environ.get("DPW", 0)), "ad_c1_": 45.3, "ad_sl_": 38.7 + float(os.environ.get("DSW", 0)), "ad_wv_": 37.1, "ad_wv8_": 36.6, "ad_wv9_": 40.0 + float(os.environ.get("DPW", 0))}
CLK = [0.0]
m.time = types.SimpleNamespace(time=lambda: CLK[0])
m._IMPORT_T0 = 0.0
m.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
m.torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda *a: (9, 0),
                                     current_device=lambda: 0)
m.torch.device = lambda *a: "cpu"
m._inv_freq = lambda *a: None
m._dev_state = lambda *a: {}
SLOTS = [n for n in ("_M1", "_M2", "_C1", "_SL", "_WV", "_WV8", "_WV9") if hasattr(m, n)]


class FakeMod:
    def wv9_cfgs(self):
        return []


def run(factor, fail):
    for n in SLOTS:
        setattr(m, n, {"mod": None, "err": None})
    CLK[0] = 5.0  # module import before _init (torch / triton imports, kernel definitions)
    built = []

    def fake_load_inline(name, **kw):
        key = next(k for k in T if name.startswith(k))
        CLK[0] += T[key] * factor
        built.append(key.strip("_").replace("ad_", ""))
        if key in fail:
            raise RuntimeError("injected late build failure")
        return FakeMod()

    cpp.load_inline = fake_load_inline
    import builtins
    pr = builtins.print
    builtins.print = lambda *a, **k: None
    try:
        m._init()
    finally:
        builtins.print = pr
    # r13: the prepare self-test runs after the builds (it cannot skip one). The fake clock does not
    # move during it, so charge the candidate's estimate. Candidates without the test add 0.
    CLK[0] += float(getattr(m, "_SELFTEST_EST_S", 0.0) or 0.0)
    skipped = [n for n in SLOTS if (getattr(m, n)["err"] or "").startswith("skipped")]
    return CLK[0], built, skipped


worst = 0.0
for factor in (1.0, 1.12, 1.15, 1.3):
    for fail in ((), ("ad_m1_",), ("ad_m2_",), ("ad_m1_", "ad_m2_"), ("ad_m1_", "ad_m2_", "ad_wv9_"),
                 ("ad_m1_", "ad_m2_", "ad_c1_", "ad_sl_", "ad_wv_", "ad_wv8_", "ad_wv9_")):
        t, built, skipped = run(factor, fail)
        worst = max(worst, t)
        print(f"x{factor:.2f} fail={'+'.join(f.strip('_')[3:] for f in fail) or '-':24s} prepare {t:6.1f} s | built "
              f"{' '.join(built)} | skipped {' '.join(skipped) or '-'}")
print(f"worst {worst:.1f} s")
