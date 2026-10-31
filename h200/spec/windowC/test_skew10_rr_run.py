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


BAD_RR = set()   # v2 test hook: side names whose stub prepare leaves RR off (window C's cold-prepare state)


class StubSide:
    def __init__(self, role, path, modname, problem, weights, sandbox, clone_weights=True):
        import skew10_rr as R
        LOADED[modname] = Path(path).name
        self.prepare_s = 0.1
        sname = modname[len("skew10_"):]
        self.f = R.Fake(sname, 0.1, modname)   # v2: the side's own name, so the stub runs its expected path
        self.state = self.f.state
        self.state.update(np_rr_ok=sname not in BAD_RR, o1_ok=R.EXPECT_O1[sname] != "off")
        self.mod = types.SimpleNamespace(_np_o1_static=lambda st, T: bool(st.get("o1_ok")) and bool(st.get("np_rr_ok")) and T <= 8)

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
    warm_calls = []
    R.warm_up = lambda a, o, runner=None: (warm_calls.append(list(a.sides)), 0)[1]   # v2: the warm-up child is not run here (it needs the real sides)
    ns = argparse.Namespace(out=str(out), seed=20261031, k=30, cases=[c[0] for c in skewlib.CASES], sides=R.SIDES, phase="all", no_graph=False, fake_run=None, ref_info=None,
                            no_warm=False, warm_only=False)
    r = R.phase_run(ns, out)
    ok &= warm_calls == [R.SIDES]   # v2: exactly one warm-up, with every side, before the measured loads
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
# v2: fail-fast. A side whose prepare left RR off (window C's s10on) stops the run before any round: rc 3, stub error files, compare INVALID
with tempfile.TemporaryDirectory() as t:
    out = Path(t)
    BAD_RR.add("s10on")
    ns = argparse.Namespace(out=str(out), seed=20261031, k=30, cases=[c[0] for c in skewlib.CASES], sides=R.SIDES, phase="all", no_graph=False, fake_run=None, ref_info=None,
                            no_warm=True, warm_only=False)
    r = R.phase_run(ns, out)
    d = torch.load(out / "pt" / "s10on__S8.pt", weights_only=False)
    ok_ff = r == 3 and "WRONG PATH after prepare" in (d["error"] or "") and d["eager"] == [] and not (out / "schedule.json").exists()
    rcc = R.phase_compare(ns, out)
    ok_ff &= rcc == 3
    print("fail-fast:", "ok" if ok_ff else "FAILED", "rc", r, "compare", rcc, "|", (d["error"] or "")[:120])
    ok &= ok_ff
    BAD_RR.clear()
print("TEST skew10_rr phase_run (stub)", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
