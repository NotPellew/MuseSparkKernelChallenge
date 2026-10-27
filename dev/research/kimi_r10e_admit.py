import contextlib
import importlib.util
import io
import itertools
import os
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.utils.cpp_extension as cpp

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PATH = os.path.join(ROOT, "problems", "attention_decode", "cand_r10_frozen_e.py")
spec = importlib.util.spec_from_file_location("r10e_admit_review", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

TIMES = {"ad_m1_": 49.1, "ad_m2_": 38.4, "ad_c1_": 45.3, "ad_sl_": 38.7,
         "ad_wv_": 37.1, "ad_wv8_": 36.6, "ad_wv9_": 40.0}
KEYS = tuple(TIMES)
SLOTS = ("_M1", "_M2", "_C1", "_SL", "_WV", "_WV8", "_WV9")
CLK = [0.0]
FAILED = set()


class FakeMod:
    def wv9_cfgs(self):
        return []


def fake_load_inline(name, **kwargs):
    key = next(k for k in KEYS if name.startswith(k))
    CLK[0] += TIMES[key] * 1.15
    BUILT.append(key)
    if key in FAILED:
        raise RuntimeError("injected failure after full build time")
    return FakeMod()


m.time = types.SimpleNamespace(time=lambda: CLK[0])
m._IMPORT_T0 = 0.0
m.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
m.torch.cuda = types.SimpleNamespace(is_available=lambda: True,
                                     get_device_capability=lambda *args: (9, 0),
                                     current_device=lambda: 0)
m.torch.device = lambda *args: "cpu"
m._inv_freq = lambda *args: None
m._dev_state = lambda *args: {}
cpp.load_inline = fake_load_inline


def run(initial, failed):
    global BUILT, FAILED
    FAILED = failed
    BUILT = []
    for name in SLOTS:
        setattr(m, name, {"mod": None, "err": None})
    CLK[0] = float(initial)
    with contextlib.redirect_stdout(io.StringIO()):
        m._init()
    for name in SLOTS:
        slot = getattr(m, name)
        assert slot["mod"] is not None or slot["err"] is not None, (initial, failed, name, slot)
    return CLK[0], tuple(BUILT)


count = 0
worst = (-1.0, None, None, None)
worst5 = (-1.0, None, None)
for initial in (0.0, 5.0, 30.0, 100.0, 200.0, 203.85, 207.9, 216.0, 218.7, 250.0, 269.0):
    for bits in range(1 << len(KEYS)):
        failed = {key for i, key in enumerate(KEYS) if bits & (1 << i)}
        end, built = run(initial, failed)
        count += 1
        if built and end > worst[0]:
            worst = (end, initial, failed, built)
        if initial == 5.0 and end > worst5[0]:
            worst5 = (end, failed, built)
        assert end <= 270.0, (initial, failed, end, built)

print(f"ALL OK {count} late-failure/admission scenarios at 1.15x build time")
print(f"worst initial=5s: {worst5[0]:.3f}s; failures={sorted(worst5[1])}; builds={worst5[2]}")
print(f"worst with a build started: {worst[0]:.3f}s; initial={worst[1]}; failures={sorted(worst[2])}; builds={worst[3]}")
end, built = run(5.0, set(KEYS))
print(f"all seven builds fail late, initial=5s: {end:.3f}s; attempted={built}")
