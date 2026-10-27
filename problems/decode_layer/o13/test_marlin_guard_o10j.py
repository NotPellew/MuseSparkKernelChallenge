"""Mock tests of o10j's no-compile guard (_marlin_jit_ready + _warm_plans): sglang is not installed locally, so its
Marlin-MoE JIT module and cache are faked.
  U1-U7  _marlin_jit_ready on a fake sglang + fake cache dirs (empty / .so with the name / without / zero size / deep /
         default ~/.cache/sglang/jit / lru_cache already filled / sglang absent)
  W-a    Marlin flagged available -> _warm_plans builds the SAFE_PLAN reference (unchanged behaviour)
  W-b    not available -> no call into the Marlin JIT (moe_wna16_marlin_gemm / _experts_marlin / _snapshot of SAFE_PLAN
         all raise if called), every _run_checked gets ref=None, exactly one log line
  W-c    no FA3/Marlin (the local box): _marlin_jit_ready is never even called, ref=None, no extra line
  W-d    SELF_CHECK_LOCAL=True keeps its meaning (reference built even without Marlin)
usage: python o13/test_marlin_guard_o10j.py <cand.py>"""
import contextlib
import functools
import io
import os
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402

mod = lc.load_module(sys.argv[1])
fails = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (" " + str(extra) if extra else ""), flush=True)
    if not cond:
        fails.append(name)


# ------------------------------------------------------------------ fake sglang
@functools.lru_cache(maxsize=None)
def _jit_moe_wna16_marlin_module():
    raise AssertionError("the JIT module must never be built by the guard")


def install_fake_sglang(with_cache_root=None):
    for n in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.moe",
              "sglang.kernels.ops.moe.moe_wna16_marlin", "sglang.kernels.jit", "sglang.kernels.jit.utils",
              "sglang.kernels.jit.utils.compile", "sglang.kernels.jit.utils.compile.cache"):
        sys.modules[n] = types.ModuleType(n)
    sys.modules["sglang.kernels.ops.moe.moe_wna16_marlin"]._jit_moe_wna16_marlin_module = _jit_moe_wna16_marlin_module
    if with_cache_root is not None:
        sys.modules["sglang.kernels.jit.utils.compile.cache"].cache_root = lambda: with_cache_root


def uninstall_fake_sglang():
    for n in [k for k in sys.modules if k == "sglang" or k.startswith("sglang.")]:
        del sys.modules[n]


def touch(path, size=1024):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * size)


home_old = os.environ.get("HOME")
env_old = os.environ.get("SGLANG_JIT_CACHE_DIR")
with tempfile.TemporaryDirectory() as td:
    home = os.path.join(td, "home")
    os.makedirs(home)
    os.environ["HOME"] = home
    os.environ.pop("SGLANG_JIT_CACHE_DIR", None)
    # U7 sglang absent
    uninstall_fake_sglang()
    check("U7 sglang absent -> False", mod._marlin_jit_ready() is False)
    install_fake_sglang()
    # U1 empty / missing cache
    check("U1 no cache dir -> False", mod._marlin_jit_ready() is False)
    jit = os.path.join(home, ".cache", "sglang", "jit")
    os.makedirs(jit)
    touch(os.path.join(home, ".cache", "sglang", "kernels.lock"), 10)
    check("U1b empty cache dir (+ kernels.lock outside it) -> False", mod._marlin_jit_ready() is False)
    # U3 other module's .so, partial build, zero-size .so
    touch(os.path.join(jit, "gptq_marlin_repack_abc", "gptq_marlin_repack_abc.so"))
    touch(os.path.join(jit, "moe_wna16_marlin_h1", "moe_wna16_marlin.o"))
    touch(os.path.join(jit, "moe_wna16_marlin_h1", "moe_wna16_marlin.so"), 0)
    check("U3 other .so / .o only / zero-size .so -> False", mod._marlin_jit_ready() is False)
    # U2 built .so with the name (default root)
    touch(os.path.join(jit, "moe_wna16_marlin_h2", "moe_wna16_marlin_h2.so"))
    check("U2 built .so named moe_wna16_marlin in ~/.cache/sglang/jit -> True", mod._marlin_jit_ready() is True)
    os.remove(os.path.join(jit, "moe_wna16_marlin_h2", "moe_wna16_marlin_h2.so"))
    check("U2b removed again -> False", mod._marlin_jit_ready() is False)
    # U4 name only in the directory, nested
    touch(os.path.join(jit, "v1", "moe_wna16_marlin_h3", "module.so"))
    check("U4 nested dir carrying the name -> True", mod._marlin_jit_ready() is True)
    os.remove(os.path.join(jit, "v1", "moe_wna16_marlin_h3", "module.so"))
    # U5 env root
    envroot = os.path.join(td, "custom")
    os.makedirs(envroot)
    os.environ["SGLANG_JIT_CACHE_DIR"] = envroot
    check("U5 SGLANG_JIT_CACHE_DIR empty -> False", mod._marlin_jit_ready() is False)
    touch(os.path.join(envroot, "moe_wna16_marlin_h4", "moe_wna16_marlin_h4.so"))
    check("U5b SGLANG_JIT_CACHE_DIR with the build -> True", mod._marlin_jit_ready() is True)
    # U5c cache_root() from sglang
    os.environ.pop("SGLANG_JIT_CACHE_DIR")
    install_fake_sglang(with_cache_root=envroot)
    check("U5c sglang cache_root() with the build -> True", mod._marlin_jit_ready() is True)
    install_fake_sglang()
    check("U5d (cache_root gone, env unset) -> False", mod._marlin_jit_ready() is False)
    # U6 module already loaded in this process
    mm = sys.modules["sglang.kernels.ops.moe.moe_wna16_marlin"]
    mm._jit_moe_wna16_marlin_module = functools.lru_cache(maxsize=None)(lambda: "built")
    check("U6a lru_cache empty -> False", mod._marlin_jit_ready() is False)
    mm._jit_moe_wna16_marlin_module()
    check("U6b lru_cache filled (module loaded in this process) -> True", mod._marlin_jit_ready() is True)
    uninstall_fake_sglang()
if home_old is not None:
    os.environ["HOME"] = home_old
if env_old is not None:
    os.environ["SGLANG_JIT_CACHE_DIR"] = env_old

# ------------------------------------------------------------------ _warm_plans with mocks
BUCKETS = list(mod.BUCKETS)[:2]
dev = torch.device("cuda")
saved = {n: getattr(mod, n) for n in ("_HAS_FA3", "_HAS_MARLIN", "SELF_CHECK_LOCAL", "_marlin_jit_ready", "_snapshot", "_run_checked",
                                      "_admit_warm", "_synthetic_input", "_fallback_chain", "BUCKETS")}
safe = dict(mod.SAFE_PLAN)


def run_warm(has_fa3, has_marlin, ready, self_check_local=False):
    log = {"snapshots": [], "refs": [], "ready_calls": 0, "jit_calls": 0}

    def fake_ready():
        log["ready_calls"] += 1
        return ready

    def fake_snapshot(data, state, plan):
        if plan.get("moe") == "marlin" and not (has_fa3 and has_marlin and ready) and not self_check_local:
            log["jit_calls"] += 1
            raise AssertionError("SAFE_PLAN (Marlin) reference was built although the JIT is not available")
        log["snapshots"].append(plan.get("moe"))
        return "REF"

    def fake_run_checked(data, state, plan, ref):
        log["refs"].append(ref)
        return plan, True, "ok"

    def boom(*a, **k):
        log["jit_calls"] += 1
        raise AssertionError("Marlin JIT entry point called")

    mod._HAS_FA3, mod._HAS_MARLIN, mod.SELF_CHECK_LOCAL = has_fa3, has_marlin, self_check_local
    mod._marlin_jit_ready, mod._snapshot, mod._run_checked = fake_ready, fake_snapshot, fake_run_checked
    mod._admit_warm = lambda b: True
    mod._synthetic_input = lambda *a, **k: {"x": 1}
    mod._fallback_chain = lambda plan: [plan]
    mod.BUCKETS = BUCKETS
    mod.moe_wna16_marlin_gemm = boom
    mod._experts_marlin = boom
    state = {"qkv_gate": torch.zeros(1, device=dev), "plans": {b: {"id": b} for b in BUCKETS}}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod._warm_plans(state)
    log["out"] = buf.getvalue()
    log["plans"] = state["plans"]
    return log


try:
    n = 3 * len(BUCKETS)
    L = run_warm(True, True, True)
    check("W-a Marlin available: reference built for every case", L["snapshots"] == ["marlin"] * n and all(r == "REF" for r in L["refs"])
          and len(L["refs"]) == n, (len(L["snapshots"]), len(L["refs"])))
    check("W-a no skip line", "marlin JIT not built" not in L["out"], L["out"][:120])
    check("W-a plans kept", L["plans"] == {b: {"id": b} for b in BUCKETS})
    L = run_warm(True, True, False)
    check("W-b not available: no SAFE_PLAN snapshot, no JIT entry call", L["snapshots"] == [] and L["jit_calls"] == 0)
    check("W-b every _run_checked got ref=None", L["refs"] == [None] * n, L["refs"][:3])
    check("W-b exactly one log line", L["out"].count("[warm] marlin JIT not built: SAFE_PLAN reference skipped (no compile in prepare)") == 1
          and L["out"].count("\n") == 1, repr(L["out"]))
    check("W-b plans kept (accepted unchecked, as with no Marlin)", L["plans"] == {b: {"id": b} for b in BUCKETS})
    L = run_warm(False, False, False)
    check("W-c no FA3/Marlin: _marlin_jit_ready never called, ref=None, no line", L["ready_calls"] == 0 and L["refs"] == [None] * n
          and L["out"] == "", (L["ready_calls"], L["out"]))
    L = run_warm(True, False, False)
    check("W-c2 FA3 only: _marlin_jit_ready never called, ref=None, no line", L["ready_calls"] == 0 and L["refs"] == [None] * n and L["out"] == "")
    L = run_warm(False, False, False, self_check_local=True)
    check("W-d SELF_CHECK_LOCAL builds the reference (lab mode unchanged)", L["snapshots"] == ["marlin"] * n and all(r == "REF" for r in L["refs"]))
finally:
    for k, v in saved.items():
        setattr(mod, k, v)
print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
sys.exit(1 if fails else 0)
