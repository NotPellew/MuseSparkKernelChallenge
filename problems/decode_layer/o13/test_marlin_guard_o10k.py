"""Mock tests of o10k's cold-Marlin guard. sglang is not installed locally, so its JIT module is faked.
  U1-U8  _marlin_jit_ready: in-process lru_cache only. A named .so (default root, env root, cache_root(), nested,
         zero-size, other module) is False. Empty cache, sglang absent, and a raising cache_info are False.
         A filled lru_cache is the only True.
  W-a    Marlin ready: SAFE_PLAN reference is built; a mocked chain is not rewritten.
  W-ready-fail  Marlin ready, real _fallback_chain / _run_checked, MS snapshots injected to fail (the review's
         probe): the chain still executes moe=marlin and the first Marlin fallback is selected.
  W-cold-fail   Marlin not ready, same injection: no snapshot has moe=marlin, _experts_marlin and
         moe_wna16_marlin_gemm are never called, and the selected plan is the board-route MoE.
  W-cold-ok     Marlin not ready, primary succeeds: the primary is kept (no Marlin call, one log line).
  W-cold-noms   Marlin not ready and state["ms"] is None: no layer snapshot at all; plan is the board route.
  W-c    no FA3/Marlin: _marlin_jit_ready is never called, ref=None, no extra line.
  W-d    SELF_CHECK_LOCAL=True with Marlin absent still builds the reference.
  A9     MS missing and Marlin cold: _a9_gate drops routes and does not snapshot. MS present: it does not take a
         Marlin plan (the check runs the ms plan).
usage: python o13/test_marlin_guard_o10k.py <cand.py>"""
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
    uninstall_fake_sglang()
    check("U7 sglang absent -> False", mod._marlin_jit_ready() is False)
    install_fake_sglang()
    check("U1 no cache dir -> False", mod._marlin_jit_ready() is False)
    jit = os.path.join(home, ".cache", "sglang", "jit")
    os.makedirs(jit)
    touch(os.path.join(home, ".cache", "sglang", "kernels.lock"), 10)
    check("U1b empty cache dir (+ kernels.lock outside it) -> False", mod._marlin_jit_ready() is False)
    touch(os.path.join(jit, "gptq_marlin_repack_abc", "gptq_marlin_repack_abc.so"))
    touch(os.path.join(jit, "moe_wna16_marlin_h1", "moe_wna16_marlin.o"))
    touch(os.path.join(jit, "moe_wna16_marlin_h1", "moe_wna16_marlin.so"), 0)
    check("U3 other .so / .o / zero-size .so -> False", mod._marlin_jit_ready() is False)
    # o10j returned True for these. o10k must not: a stale .so still compiles.
    touch(os.path.join(jit, "moe_wna16_marlin_h2", "moe_wna16_marlin_h2.so"))
    check("U2 named .so in ~/.cache/sglang/jit -> False (disk probe removed)", mod._marlin_jit_ready() is False)
    touch(os.path.join(jit, "v1", "moe_wna16_marlin_h3", "module.so"))
    check("U4 nested dir carrying the name -> False", mod._marlin_jit_ready() is False)
    envroot = os.path.join(td, "custom")
    os.makedirs(envroot)
    os.environ["SGLANG_JIT_CACHE_DIR"] = envroot
    touch(os.path.join(envroot, "moe_wna16_marlin_h4", "moe_wna16_marlin_h4.so"))
    check("U5 SGLANG_JIT_CACHE_DIR with a build -> False", mod._marlin_jit_ready() is False)
    os.environ.pop("SGLANG_JIT_CACHE_DIR", None)
    install_fake_sglang(with_cache_root=envroot)
    check("U5c sglang cache_root() with a build -> False", mod._marlin_jit_ready() is False)
    install_fake_sglang()
    mm = sys.modules["sglang.kernels.ops.moe.moe_wna16_marlin"]
    mm._jit_moe_wna16_marlin_module = functools.lru_cache(maxsize=None)(lambda: "built")
    check("U6a lru_cache empty -> False", mod._marlin_jit_ready() is False)
    mm._jit_moe_wna16_marlin_module()
    check("U6b lru_cache filled (module loaded in this process) -> True", mod._marlin_jit_ready() is True)
    def boom_info():
        raise RuntimeError("cache_info failed")
    mm._jit_moe_wna16_marlin_module.cache_info = boom_info
    check("U8 cache_info raises -> False", mod._marlin_jit_ready() is False)
    uninstall_fake_sglang()
if home_old is not None:
    os.environ["HOME"] = home_old
if env_old is not None:
    os.environ["SGLANG_JIT_CACHE_DIR"] = env_old

# ------------------------------------------------------------------ chain shape (real _fallback_chain, no GPU work)
plan1 = dict(mod.DEFAULT_PLANS[1])
raw_moes = [c["moe"] for c in mod._fallback_chain(plan1)]
check("chain T1 is ms, ms, then three marlin (the review's sequence)",
      raw_moes == ["ms", "ms", "marlin", "marlin", "marlin"], raw_moes)
board1 = mod._board_moe(plan1)
check("board route is moe=ms and a9 cleared",
      board1["moe"] == "ms" and board1.get("a9_s") == 0 and board1.get("a9_f") == 0 and board1.get("a9_f") != plan1.get("a9_f"))
# _marlin_route is false unless Marlin imported, so the unit check has to set the flag the warm tests set.
_had_marlin = mod._HAS_MARLIN
mod._HAS_MARLIN = True
cold1 = mod._cold_chain(plan1, {"ms": object()})
check("cold chain has no marlin and ends on the board route",
      [c["moe"] for c in cold1] == ["ms", "ms", "ms"] and cold1[-1] == board1, [c["moe"] for c in cold1])
check("cold chain with MS missing is empty (every route would call Marlin)",
      mod._cold_chain(plan1, {}) == [], [c["moe"] for c in mod._cold_chain(plan1, {})])
mod._HAS_MARLIN = _had_marlin
check("_fallback_chain itself still ends on SAFE_PLAN",
      mod._fallback_chain(plan1)[-1]["moe"] == "marlin" and mod.SAFE_PLAN["moe"] == "marlin")

# ------------------------------------------------------------------ _warm_plans
BUCKETS = (1,)
dev = torch.device("cuda")
saved = {n: getattr(mod, n) for n in ("_HAS_FA3", "_HAS_MARLIN", "SELF_CHECK_LOCAL", "_marlin_jit_ready", "_snapshot",
                                      "_run_checked", "_admit_warm", "_synthetic_input", "_fallback_chain", "BUCKETS",
                                      "_agree", "_experts_marlin")}
LOG_LINE = "[warm] marlin JIT not built: Marlin fallbacks skipped; chain ends on the board-route MoE (no compile in prepare)"


def arm(log):
    def boom(*a, **k):
        log["jit"] += 1
        raise AssertionError("Marlin JIT entry point called")
    mod._experts_marlin = boom
    mod.moe_wna16_marlin_gemm = boom


def run_warm(has_fa3, has_marlin, ready, self_check_local=False, real_chain=False, fail_ms=False, with_ms=True,
             buckets=BUCKETS):
    log = {"moes": [], "refs": [], "ready_calls": 0, "jit": 0, "checked": []}

    def fake_ready():
        log["ready_calls"] += 1
        return ready

    def fake_snapshot(data, state, plan):
        moe = plan.get("moe")
        log["moes"].append(moe)
        # The reference snapshot and every candidate both come through here. A Marlin plan while cold is the bug.
        if moe == "marlin" and not (has_fa3 and has_marlin and ready) and not self_check_local:
            log["jit"] += 1
            raise AssertionError("Marlin plan was snapshotted although the JIT is not ready")
        if fail_ms and moe == "ms":
            raise RuntimeError("injected MS snapshot failure")
        return "SNAP"

    def fake_run_checked(data, state, plan, ref):
        log["checked"].append(plan.get("moe"))
        log["refs"].append(ref)
        return plan, True, "ok"

    def fake_agree(snap, ref):
        return True, True, "ok"

    mod._HAS_FA3, mod._HAS_MARLIN, mod.SELF_CHECK_LOCAL = has_fa3, has_marlin, self_check_local
    mod._marlin_jit_ready = fake_ready
    mod._snapshot = fake_snapshot
    mod._admit_warm = lambda b: True
    mod._synthetic_input = lambda *a, **k: {"x": 1}
    mod.BUCKETS = buckets
    arm(log)
    if real_chain:
        # real _fallback_chain, real _run_checked, real _cold_chain. Only the snapshot (and the JIT entries) are fake.
        mod._run_checked = saved["_run_checked"]
        mod._fallback_chain = saved["_fallback_chain"]
        mod._agree = fake_agree
    else:
        mod._run_checked = fake_run_checked
        mod._fallback_chain = lambda plan: [plan]
    plans = {b: dict(mod.DEFAULT_PLANS[b]) for b in buckets}
    state = {"qkv_gate": torch.zeros(1, device=dev), "plans": {b: dict(p) for b, p in plans.items()}}
    if with_ms:
        state["ms"] = {"sentinel": True}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod._warm_plans(state)
    log["out"] = buf.getvalue()
    log["plans"] = state["plans"]
    log["orig"] = plans
    return log


try:
    n = 3 * len(BUCKETS)
    L = run_warm(True, True, True)
    check("W-a Marlin ready: SAFE_PLAN reference built, chain not rewritten",
          L["moes"] == ["marlin"] * n and all(r == "SNAP" for r in L["refs"]) and L["checked"] == ["ms"] * n
          and L["jit"] == 0, (L["moes"], L["checked"]))
    # mocked chain returns {"id" is absent}; the plan we stored has moe=ms, and run_checked returns that same dict.
    check("W-a no skip line, plans kept",
          "marlin JIT not built" not in L["out"] and L["plans"] == L["orig"], L["out"][:160])

    L = run_warm(True, True, True, real_chain=True, fail_ms=True)
    first = next(c for c in mod._fallback_chain(L["orig"][1]) if c["moe"] == "marlin")
    check("W-ready-fail: Marlin fallbacks still run and the first one is selected",
          "marlin" in L["moes"] and L["plans"][1] == first and L["jit"] == 0 and "marlin JIT not built" not in L["out"],
          (L["moes"][:8], L["plans"][1].get("moe")))

    L = run_warm(True, True, False, real_chain=True, fail_ms=True)
    check("W-cold-fail: no Marlin snapshot and no JIT entry",
          "marlin" not in L["moes"] and L["jit"] == 0 and all(m == "ms" for m in L["moes"]), L["moes"][:12])
    check("W-cold-fail: selected plan is the board-route MoE",
          L["plans"][1] == mod._board_moe(L["orig"][1]),
          (L["plans"][1].get("moe"), L["plans"][1].get("a9_f")))
    check("W-cold-fail: exactly one log line", L["out"].count(LOG_LINE) == 1, L["out"].count(LOG_LINE))

    L = run_warm(True, True, False, real_chain=True, fail_ms=False)
    check("W-cold-ok: primary kept, no Marlin call, one log line",
          L["plans"] == L["orig"] and "marlin" not in L["moes"] and L["jit"] == 0 and L["out"].count(LOG_LINE) == 1,
          L["moes"][:6])

    L = run_warm(True, True, False, real_chain=True, fail_ms=True, with_ms=False)
    check("W-cold-noms: MS missing runs nothing and still selects the board route",
          L["moes"] == [] and L["jit"] == 0 and L["plans"][1] == mod._board_moe(L["orig"][1])
          and L["out"].count(LOG_LINE) == 1, L["moes"])

    L = run_warm(False, False, False)
    check("W-c no FA3/Marlin: ready() never called, ref=None, no line",
          L["ready_calls"] == 0 and L["refs"] == [None] * n and L["out"] == "" and L["jit"] == 0,
          (L["ready_calls"], L["out"]))
    L = run_warm(True, False, False)
    check("W-c2 FA3 only: ready() never called, ref=None, no line",
          L["ready_calls"] == 0 and L["refs"] == [None] * n and L["out"] == "")
    L = run_warm(False, True, False, real_chain=True, fail_ms=True)
    check("W-c3 Marlin without FA3, cold: still no Marlin execution, board route",
          "marlin" not in L["moes"] and L["jit"] == 0 and L["plans"][1] == mod._board_moe(L["orig"][1])
          and L["ready_calls"] >= 1, L["moes"][:8])
    L = run_warm(False, True, True, real_chain=True, fail_ms=True)
    check("W-c4 Marlin ready without FA3: fallbacks unchanged (Marlin still selected)",
          "marlin" in L["moes"] and L["plans"][1].get("moe") == "marlin" and "marlin JIT not built" not in L["out"],
          L["moes"][:8])

    L = run_warm(False, False, False, self_check_local=True)
    check("W-d SELF_CHECK_LOCAL builds the reference when Marlin is absent",
          L["moes"] == ["marlin"] * n and all(r == "SNAP" for r in L["refs"]) and L["jit"] == 0)
    L = run_warm(True, True, False, self_check_local=True, real_chain=True, fail_ms=False)
    check("W-d2 SELF_CHECK_LOCAL does not snapshot SAFE_PLAN while Marlin is cold",
          "marlin" not in L["moes"] and L["jit"] == 0, L["moes"][:6])

    # _a9_gate: MS missing + cold -> no snapshot. MS present + cold -> the check's plans stay moe=ms.
    def run_a9(with_ms, ready):
        log = {"moes": [], "jit": 0, "ready_calls": 0}

        def fake_ready():
            log["ready_calls"] += 1
            return ready

        def fake_snapshot(data, state, plan):
            log["moes"].append(plan.get("moe"))
            if plan.get("moe") == "marlin":
                log["jit"] += 1
                raise AssertionError("a9 snapshotted Marlin")
            raise RuntimeError("stop after recording the plan")

        mod._HAS_FA3, mod._HAS_MARLIN, mod.SELF_CHECK_LOCAL = True, True, False
        mod._marlin_jit_ready = fake_ready
        mod._snapshot = fake_snapshot
        # _a9_gate indexes data["config"] and data["page_table"].shape before the snapshot.
        mod._synthetic_input = lambda *a, **k: {"config": {}, "page_table": torch.zeros(1, 1, device=dev)}
        mod._admit_a9 = lambda *a, **k: True
        mod._attn_choice = lambda *a, **k: ("sl2", (2, 0), 0)
        arm(log)
        plan = dict(mod.DEFAULT_PLANS[1])
        plan["a9_f"] = ("sl2", (2, 0), 0)
        state = {"qkv_gate": torch.zeros(1, device=dev), "plans": {1: plan}}
        if with_ms:
            state["ms"] = {"sentinel": True}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod._a9_gate(state)
        log["out"] = buf.getvalue()
        log["plan"] = state["plans"][1]
        return log

    L = run_a9(False, False)
    check("A9 MS missing + cold: no snapshot, routes dropped",
          L["moes"] == [] and L["jit"] == 0 and L["plan"].get("a9_f") == 0 and L["plan"].get("a9_s") == 0
          and "a9 checks skipped" in L["out"], (L["moes"], L["plan"].get("a9_f")))
    L = run_a9(True, False)
    check("A9 MS present + cold: checks run the ms plan, not Marlin",
          L["moes"] and set(L["moes"]) == {"ms"} and L["jit"] == 0 and "a9 checks skipped" not in L["out"],
          L["moes"][:6])
    L = run_a9(False, True)
    check("A9 MS missing + Marlin ready: the gate is not skipped (o10j behaviour)",
          "a9 checks skipped" not in L["out"] and L["moes"], L["out"][:120])
finally:
    for k, v in saved.items():
        setattr(mod, k, v)

print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
sys.exit(1 if fails else 0)
