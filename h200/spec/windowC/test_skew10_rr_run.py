#!/usr/bin/env python3
"""Desk test of skew10_rr.phase_run (the GPU path) with a STUB replica_core and stub sides: proves the control flow, the file layout, the graph phase and the
compare + scorer chain run without a typo; it proves nothing about the real candidates. Needs a CUDA device (any: the local sm_120 card, via dev/gpurun):
  PYTHONDONTWRITEBYTECODE=1 OKC_MEM=4G dev/gpurun .venv-judge/bin/python -I h200/spec/windowC/test_skew10_rr_run.py"""
import argparse
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

rc = types.ModuleType("replica_core")
rc.gpu_env = lambda: {"gpu": "STUB", "torch": torch.__version__, "cuda": torch.version.cuda, "mem_gb": 16.0}


class Prob:
    def __init__(self, name, small_weights=False):
        self.ref = types.SimpleNamespace(ref_front=lambda data, weights, query_dtype=None: {"front": 1})

    def make_weights(self, cases):
        return {"w": torch.ones(4, device="cuda")}

    def check(self, data, out, static, weights):
        return True, "ok"


LOADED = {}   # modname -> file the driver asked rc.Side to import


class StubSide:
    def __init__(self, role, path, modname, problem, weights, sandbox, clone_weights=True):
        import skew10_rr as R
        LOADED[modname] = Path(path).name
        self.prepare_s = 0.1
        self.f = R.Fake(role, 0.1 if "s10" in modname else 0.1, modname)
        self.state = self.f.state

    def call(self, static):
        return self.f.call(static)


rc.Problem, rc.Side = Prob, StubSide
rc.sandbox_dir = lambda prefix: Path(tempfile.mkdtemp(prefix=prefix))
rc.clone_data = lambda d: dict(d)
rc.copy_inplace = lambda dst, src: dst.update(src)


class G:
    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()


rc.capture = lambda fn: (G(fn), fn())
sys.modules["replica_core"] = rc
import skew10_rr as R  # noqa: E402
import skewlib  # noqa: E402


def build_case(ref, weights, name, T, same, layer):
    return {"T": T}, {"name": name, "T": T, "seed": 1, "local_start": 0, "target": same, "hist": torch.zeros(32), "ref_ids": torch.zeros(T, 8, dtype=torch.int32)}


skewlib.build_case = build_case
ok = True
with tempfile.TemporaryDirectory() as t:
    out = Path(t)
    ns = argparse.Namespace(out=str(out), seed=20261031, k=30, cases=[c[0] for c in skewlib.CASES], sides=R.SIDES, phase="all", no_graph=False, fake_run=None, ref_info=None)
    r = R.phase_run(ns, out)
    print("phase_run rc", r)
    ok &= r == 0
    ok &= (out / "schedule.json").exists() and len(list((out / "pt").glob("*__*.pt"))) == 48 + 6
    d = torch.load(out / "pt" / "s10on__S9.pt", weights_only=False)
    ok &= len(d["eager"]) == 30 and len(d["graph"]) == 2 and d["graph_check"][0] and d["eager_check"][0]
    ok &= len(R.SIDES) == 8 and LOADED.get("skew10_s9onB") == "v_aa_s9on.py" and LOADED.get("skew10_s9on") == "s9_o1on.py" and len(LOADED) == 8
    print("loaded:", LOADED)
    d = torch.load(out / "pt" / "s9onB__S9.pt", weights_only=False)
    ok &= len(d["eager"]) == 30 and d["graph"] == []
    d = torch.load(out / "pt" / "s9on__S9.pt", weights_only=False)
    ok &= len(d["eager"]) == 30 and d["graph"] == []
    rc2 = R.phase_run(ns, out)   # a rerun into a non-empty directory must refuse
    ok &= rc2 == 2
    rcc = R.phase_compare(ns, out)
    ok &= rcc == 0
    p = subprocess.run([sys.executable, str(R.SCORER), str(out / "pt"), "--k", "30"], capture_output=True, text=True)
    print(p.stdout.strip().splitlines()[-1])
    ok &= p.returncode == 0
print("TEST skew10_rr phase_run (stub)", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
