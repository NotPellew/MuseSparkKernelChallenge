"""o10k (decode round 13) = o10j + a complete cold-prepare guard for SGLang's Marlin MoE JIT. No CUDA source, plan or
table changes: every CUDA source string is byte-identical to o10j (the generator asserts that, and exactly one match
per edit below).

o10j skipped only the SAFE_PLAN reference snapshot when moe_wna16_marlin was not already built. Two gaps
(dev/research/kimi_presubmit_o10j_r18fc.md):

1. _warm_plans still walked _fallback_chain, whose later entries (and the all-failed assignment) are moe="marlin".
   A primary-plan failure on a cold container still compiled the ~217 s module. The same call is what _layer uses
   when state["ms"] is None, including inside _a9_gate.
2. _marlin_jit_ready() treated any non-empty .so whose path contains moe_wna16_marlin as built. SGLang's cache is
   content-addressed, so a stale or mismatched file still compiles on the real call.

Fix, only when the module is NOT already loaded in this process (when it is, warm-up is o10j's):
  (a) _marlin_jit_ready() is the in-process lru_cache check only. Any doubt or error is False.
  (b) _warm_plans drops every Marlin route from the fallback chain and ends that chain on the board route with our
      MoE kernels (moe="ms" via _board_route). One log line. The all-failed assignment uses that board route, not
      SAFE_PLAN.
  (c) _a9_gate returns without running a layer when MS was not built and Marlin is cold (that layer would compile it).
usage: python o13/make_o10k.py <cand_o10j_frozen.py | cand_o10j_cz_frozen.py> <out.py>"""
import ast
import difflib
import hashlib
import sys

BASES = {"721a9754c395df3b0e30dd363e69f8a0": "cz", "e4018908ec5ef027958c5d9874a16dd2": "plain"}

# ---- edit 1: in-process module only. A name-matched .so is not evidence the next call will skip ninja.
OLD_READY = '''def _marlin_jit_ready():
    """o10j: True only if SGLang's Marlin-MoE JIT module can be used WITHOUT compiling it: already built in this process,
    or a built .so with the module's name in SGLang's JIT cache (SGLANG_JIT_CACHE_DIR, else ~/.cache/sglang/jit). The
    judge image ships an empty cache and the first moe_wna16_marlin_gemm call compiles the module with ninja (~217 s on
    the H200, over the 300 s prepare limit). Any doubt or error answers False."""
    try:
        import os

        import sglang.kernels.ops.moe.moe_wna16_marlin as mm

        info = getattr(getattr(mm, "_jit_moe_wna16_marlin_module", None), "cache_info", None)
        if info is not None and info().currsize > 0:
            return True
        roots = [os.environ.get("SGLANG_JIT_CACHE_DIR"), os.path.join(os.path.expanduser("~"), ".cache", "sglang", "jit")]
        try:
            from sglang.kernels.jit.utils.compile.cache import cache_root

            roots.append(str(cache_root()))
        except Exception:  # noqa: BLE001
            pass
        seen = set()
        for root in roots:
            if not root or root in seen or not os.path.isdir(root):
                continue
            seen.add(root)
            base = root.rstrip(os.sep).count(os.sep)
            for dp, dn, files in os.walk(root):
                if dp.count(os.sep) - base >= 4:
                    dn[:] = []
                for f in files:
                    p = os.path.join(dp, f)
                    if f.endswith(".so") and "moe_wna16_marlin" in p[len(root):] and os.path.getsize(p) > 0:
                        return True
        return False
    except Exception:  # noqa: BLE001
        return False


'''

NEW_READY = '''def _marlin_jit_ready():
    """o10k: True only when SGLang's Marlin-MoE JIT module is already loaded in this process (its lru_cache is
    filled). A .so on disk is not enough: the cache is content-addressed, so a stale or mismatched module still
    compiles on the real call (~217 s, over the 300 s prepare limit). Any doubt or error answers False."""
    try:
        import sglang.kernels.ops.moe.moe_wna16_marlin as mm

        info = getattr(getattr(mm, "_jit_moe_wna16_marlin_module", None), "cache_info", None)
        return bool(info is not None and info().currsize > 0)
    except Exception:  # noqa: BLE001
        return False


def _marlin_route(plan, state):
    """True when _layer would call _experts_marlin. Prepare shapes have T <= 256, under the MS cap of 1024."""
    if not _HAS_MARLIN or state.get("force_fallback"):
        return False
    return not (plan.get("moe") == "ms" and state.get("ms") is not None)


def _board_moe(plan):
    """Board route on our MoE kernels: optional attention / cuBLASLt / compressed projections cleared, moe forced to ms."""
    out = _board_route(plan)
    out["moe"] = "ms"
    return out


def _cold_chain(plan, state):
    """_fallback_chain with every Marlin route removed. SAFE_PLAN (moe=marlin) is replaced by the board-route MoE."""
    chain = _fallback_chain(plan)
    kept = [c for c in chain if not _marlin_route(c, state)]
    board = _board_moe(plan)
    if not _marlin_route(board, state) and (not kept or kept[-1] != board):
        kept.append(board)
    return kept


'''

# ---- edit 2: warm-up never runs or selects a Marlin route while the module is cold
OLD_WARM = '''def _warm_plans(state):
    """Compile every bucket's plan on small synthetic inputs (both layer kinds and a non-unit kv scale),
    shrinking pipeline depth on OutOfResources; with FA3 and Marlin present, also check each plan
    against SAFE_PLAN and fall back to it on a mismatch."""
    dev = state["qkv_gate"].device
    lines = []
    _BUDGET.update(t=None, warm_dts=[])
    # o10j: the SAFE_PLAN reference runs SGLang's Marlin experts, whose JIT build would be compiled here (~217 s cold)
    marlin_ref = _HAS_FA3 and _HAS_MARLIN and _marlin_jit_ready()
    if _HAS_FA3 and _HAS_MARLIN and not marlin_ref:
        lines.append("[warm] marlin JIT not built: SAFE_PLAN reference skipped (no compile in prepare)")
    for b in BUCKETS:
        batch, q_len = (b, 1) if b <= 64 else (b // 8, 8)
        plan = state["plans"][b]
        if not _admit_warm(b):  # o9j: past the failsafe limit: optional routes -> board route, unchecked
            state["plans"][b] = _board_route(plan)
            lines.append(f"[warm] T{b}: not admitted (prepare budget): board route, unchecked")
            continue
        for layer, kv in (("sliding", 1.0), ("full", 1.0), ("sliding", 0.5)):
            data = _synthetic_input(batch, q_len, 600, layer, dev, seed=7 * b + len(layer), kv_scale=kv)
            ref = None
            if marlin_ref or SELF_CHECK_LOCAL:
                ref = _snapshot(data, state, dict(SAFE_PLAN))
            for i, cand in enumerate(_fallback_chain(plan)):
                ran, ok, msg = _run_checked(data, state, cand, ref)
                if ok:
                    break
                lines.append(f"[warm] T{b} {layer} kv{kv}: {msg} -> fallback {i + 1}")
            plan = ran if ok else dict(SAFE_PLAN)
'''

NEW_WARM = '''def _warm_plans(state):
    """Compile every bucket's plan on small synthetic inputs (both layer kinds and a non-unit kv scale),
    shrinking pipeline depth on OutOfResources; with FA3 and Marlin present, also check each plan
    against SAFE_PLAN and fall back to it on a mismatch. o10k: if Marlin's JIT module is not already
    loaded, Marlin routes are not run and the mismatch fallback is the board-route MoE instead."""
    dev = state["qkv_gate"].device
    lines = []
    _BUDGET.update(t=None, warm_dts=[])
    # o10k: cold = Marlin is imported but its JIT module is not loaded. The experts call does not need FA3,
    # so a missing FA3 is still cold when the module is not loaded. When it IS loaded, marlin_ref matches o10j.
    marlin_ref = _HAS_FA3 and _HAS_MARLIN and _marlin_jit_ready()
    marlin_cold = _HAS_MARLIN and not marlin_ref and (_HAS_FA3 or not _marlin_jit_ready())
    if marlin_cold:
        lines.append("[warm] marlin JIT not built: Marlin fallbacks skipped; chain ends on the board-route MoE (no compile in prepare)")
    for b in BUCKETS:
        batch, q_len = (b, 1) if b <= 64 else (b // 8, 8)
        plan = state["plans"][b]
        base = plan
        if not _admit_warm(b):  # o9j: past the failsafe limit: optional routes -> board route, unchecked
            state["plans"][b] = _board_moe(plan) if marlin_cold else _board_route(plan)
            lines.append(f"[warm] T{b}: not admitted (prepare budget): board route, unchecked")
            continue
        for layer, kv in (("sliding", 1.0), ("full", 1.0), ("sliding", 0.5)):
            data = _synthetic_input(batch, q_len, 600, layer, dev, seed=7 * b + len(layer), kv_scale=kv)
            ref = None
            # o10k: the SAFE_PLAN reference itself calls Marlin. Do not build it while the module is cold.
            if not marlin_cold and (marlin_ref or SELF_CHECK_LOCAL):
                ref = _snapshot(data, state, dict(SAFE_PLAN))
            chain = _cold_chain(plan, state) if marlin_cold else _fallback_chain(plan)
            if marlin_cold and not chain:
                # MS was not built, so the board route would also call Marlin. Select it, but do not run it.
                plan = _board_moe(base)
                continue
            for i, cand in enumerate(chain):
                ran, ok, msg = _run_checked(data, state, cand, ref)
                if ok:
                    break
                lines.append(f"[warm] T{b} {layer} kv{kv}: {msg} -> fallback {i + 1}")
            if marlin_cold and (not ok or _marlin_route(ran, state)):
                plan = _board_moe(base)  # never SAFE_PLAN: that assignment is the Marlin compile
            else:
                plan = ran if ok else dict(SAFE_PLAN)
'''

# ---- edit 3: _a9_gate runs the layer. With MS missing that is _experts_marlin even for moe="ms".
OLD_A9 = '''    lines = []
    for b, plan in state["plans"].items():
'''

NEW_A9 = '''    lines = []
    # o10k: MS missing and Marlin's module not loaded -> every a9 check would compile Marlin. Drop the routes.
    if _HAS_MARLIN and state.get("ms") is None and not state.get("force_fallback") and not _marlin_jit_ready():
        for plan in state["plans"].values():
            plan["a9_s"] = plan["a9_f"] = plan["a9_s_fb"] = plan["a9_f_fb"] = 0
        print("[a9] marlin JIT not built and MS MoE unavailable: a9 checks skipped (no compile in prepare)", flush=True)
        return
    for b, plan in state["plans"].items():
'''


def _cuda_strings(src):
    """String constants that are device source. Docstrings and Python comments are not included."""
    marks = ("__global__", "__device__", "mma.sync", "#include", "cp.async")
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and any(m in node.value for m in marks):
            out.append(node.value)
    return out


def main():
    base_path, out_path = sys.argv[1:3]
    raw = open(base_path, "rb").read()
    kind = BASES.get(hashlib.md5(raw).hexdigest())
    assert kind, "base is not cand_o10j_frozen.py / cand_o10j_cz_frozen.py"
    src = raw.decode()
    new = src
    for old, rep in ((OLD_READY, NEW_READY), (OLD_WARM, NEW_WARM), (OLD_A9, NEW_A9)):
        c = new.count(old)
        assert c == 1, ("anchor matches", c, old[:80])
        new = new.replace(old, rep, 1)
    assert 'if f.endswith(".so") and "moe_wna16_marlin" in p[len(root):]' not in new
    old_cu, new_cu = _cuda_strings(src), _cuda_strings(new)
    assert old_cu == new_cu, ("a CUDA source string changed", len(old_cu), len(new_cu))
    diff = [ln for ln in difflib.unified_diff(src.splitlines(), new.splitlines(), lineterm="")
            if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
    bad = [ln for ln in diff if any(s in ln for s in ("__global__", "mma.sync", "#include", "__device__"))]
    assert not bad, bad[:3]
    open(out_path, "w").write(new)
    print("wrote", out_path, kind, hashlib.md5(new.encode()).hexdigest(), "diff_lines", len(diff))


main()
