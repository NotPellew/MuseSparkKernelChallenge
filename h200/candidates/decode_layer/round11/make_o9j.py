"""Round o9 stage 3: o9j = cand_o9i_frozen.py with ONLY the prepare build / budget logic changed (Kimi o9i review
BLOCKER, dev/research/kimi_presubmit_decode_o9i.md): every CUDA / C++ source string, kernel, plan and route is
unchanged; when every build succeeds in time the frozen plans and routes are identical to o9i's.

o9i's _build_ok tested elapsed time only BEFORE an optional build (185 s), reserved neither that build's duration nor
the mandatory work after it; the combined builds and the separate C1 / SL fallbacks were unguarded, MoE and lsk built
afterwards, the a9 guard (280 s) came too late and _warm_plans had no deadline: a late combined-build failure at
1.12-1.15x the slow-node build times reached 301-309 s before the a9 gate (limit 300 s).

o9j:
  1. Mandatory builds first, always run: the board route's MS MoE (_ms_setup), lsk + boundary kernels (_lsk_setup),
     C1, SL v1. Then the combined C1 + SL2 / SL v1 + WV8 + WV9 builds, then separate SL2 / WV8 / WV9 (only those
     whose combined build failed or was not admitted), then cuBLASLt, the a9 self-checks, the warm-up.
  2. One deadline PREP_DEADLINE_S = 250 s for builds + a9 + warm-up. Every optional piece of work (sl2 / wv8 / wv9 /
     cuBLASLt / each a9 check / the compressed twin's cz) is admitted only if
         elapsed + est * factor + reserve(remaining mandatory builds + a9 checks + warm-up) * factor <= 250 s,
     est = the slow-node class durations (PREP_EST_S), factor = max(1.35, 1.1 x this node's measured speed ratio on
     the builds already done). A combined build (its mandatory part inside) must in addition survive failing at its
     very end: elapsed + (est + est(mandatory part alone)) * factor + mandatory + warm-up reserve <= PREP_FAILSAFE_S
     = 290 s; if not admitted its mandatory part builds alone. A mandatory build that does not fit still runs, but
     then every optional piece of work is dropped ("lean").
  3. A combined-build failure rebuilds only its mandatory part; optional parts only if admitted. Routes whose module
     is missing fall back (_a9_prune, before the gate): wv9 -> its a9_*_fb route if that module exists, else the board
     route (o9i's gate did the same, after generating each shape's synthetic input).
  4. The a9 gate admits each check against the deadline (warm-up reserved; measured mean per check once known);
     each warm-up bucket must end by PREP_FAILSAFE_S, else that bucket keeps its plan with its optional routes (a9,
     cuBLASLt, compressed projections) reset to the board route, unchecked (_board_route).
  5. One "[budget] ..." line per admission decision; "[budget] prepare done at ..." at the end.
usage: python make_o9j.py <cand_o9i_frozen.py> <out.py> [--any-base]   (--any-base: a later lineage of o9i, e.g. o10*;
       every anchor is still asserted)
o10 lineage (o11, 2026-10-26): the estimates follow the base's builds: MS with the r17 DFL table + _ms_df_check
(o10e: 15 variants, cold sm_90a build x1.066 of o9i's, + the in-setup DF check) -> "ms" 55 s; SL + WV8 + WV9 +
merge_t / merge_tu (o10b+: x1.02) -> "swv" 41 s (o11/time_builds_o9i_o10e.log). o9i itself still gives o9j byte-exact.
"""
import hashlib
import sys

BASE_MD5 = "4e054ab0fa4263534e40d48b7f7b4ba5"  # cand_o9i_frozen.py (O9-11 0ce7724fd4824463 1.7146x)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
base_path, out_path = args[:2]
src = open(base_path).read()
if "--any-base" not in sys.argv:
    assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base changed (use --any-base for a later lineage)"


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


def rep_soft(s, old, new):
    """Comment / docstring only: applied when present (later lineages may have reworded it)."""
    return s.replace(old, new) if s.count(old) == 1 else s


# ---- 1. the o9i budget constants and _build_ok -> the o9j admission block
src = rep(src, '''_SWV = {"mod": None, "err": None}
PREP_BUILD_BUDGET_S = 185.0  # sl2 / wv8 / wv9 start only below this (MoE + lsk + cuBLASLt + gates must fit in 300 s)
PREP_LT_BUDGET_S = 245.0  # cuBLASLt (~14 s build + checks) starts only below this (a9 gate + warm-up ~15 s follow)
''', '''_SWV = {"mod": None, "err": None}
''')
src = rep_soft(src, '''builders then return it); on failure they stay empty and the separate builds run as before."""''',
               '''builders then return it); on failure they stay empty (o9j: SL v1 then builds alone, WV8 / WV9 only if
    admitted by the prepare budget)."""''')
src = rep_soft(src, '''_C1 / _SL2 slots point at it; on failure the separate builds run as before."""''',
               '''_C1 / _SL2 slots point at it; on failure they stay empty (o9j: C1 then builds alone, SL2 only if admitted
    by the prepare budget)."""''')

old_build_ok = '''def _build_ok(slot, name, budget=None):
    """An optional module (a9 routes / cuBLASLt; the board routes remain without it) is built only while prepare is
    below its budget; a skipped module drops its routes in the a9 gate (cuBLASLt: cuBLAS stays), like a failed build."""
    budget = PREP_BUILD_BUDGET_S if budget is None else budget
    if slot["mod"] is not None or time.time() - _PREP_T0[0] < budget:
        return True
    print(f"[prep] {name} build skipped at {time.time() - _PREP_T0[0]:.0f}s (budget {budget:.0f}s)", flush=True)
    return False
'''
budget_block = '''# ---- o9j: one prepare deadline; admission for EVERY build, every a9 check and the warm-up (o9i review blocker)
# The judge kills prepare() at 300 s; each load_inline build costs 37-50 s on its slow node class. Mandatory builds
# (the board route: MS MoE, lsk + boundary kernels, C1, SL v1) run first and always. Optional work (SL2 / WV8 / WV9,
# cuBLASLt, each a9 self-check, the compressed twin's cz) starts only if predicted to end, with the remaining mandatory
# builds, a9 checks and warm-up reserved, by PREP_DEADLINE_S. A combined build must also survive failing at its very
# end (its mandatory part then builds alone) by PREP_FAILSAFE_S; so must each warm-up bucket (else: board route).
PREP_DEADLINE_S = 250.0
PREP_FAILSAFE_S = 290.0
PREP_SAFETY = 1.35  # x the slow-node durations below; 1.1 x this node's measured build-speed ratio when that is larger
PREP_EST_S = {  # slow judge node class (O9-4 / O9-10 / O9-11 logs), s; ms / lsk incl. setup; a9 per check, warm per bucket
    "ms": 50.0, "lsk": 22.5, "c1": 42.0, "sl": 38.0, "csl2": 45.5, "swv": 40.0, "sl2": 39.5, "wv8": 37.5, "wv9": 37.5,
    "lt": 15.0, "cz": 22.5, "a9": 0.8, "warm": 1.0}
_BUDGET: dict = {"need": set(), "done": set(), "act": 0.0, "est": 0.0, "lean": False, "a9_left": 0, "warm_left": 0,
                 "t": None, "a9_dts": [], "warm_dts": []}


def _bt():
    return time.time() - _PREP_T0[0]


def _bfactor():
    """PREP_SAFETY, or 1.1 x this node's speed (actual / slow-node estimate over the successful builds) if larger."""
    r = _BUDGET["act"] / _BUDGET["est"] if _BUDGET["est"] >= 30.0 else 0.0
    return max(PREP_SAFETY, 1.1 * r)


def _best(kind):
    """a9 (per check) / warm (per bucket) estimate: the static one, or the mean measured so far if larger."""
    d = _BUDGET[kind + "_dts"]
    return max(PREP_EST_S[kind], sum(d) / len(d) if d else 0.0)


def _budget_init(need):
    _BUDGET.update(need={k for k, v in need.items() if v}, done=set(), act=0.0, est=0.0, lean=False, t=None,
                   a9_dts=[], warm_dts=[], warm_left=len(BUCKETS),
                   a9_left=sum(bool(p.get("a9_s")) + bool(p.get("a9_f")) for p in DEFAULT_PLANS.values()))


def _breserve(skip=None, a9=True):
    """(seconds x factor, names): mandatory builds still to run (minus skip) + a9 checks + warm-up buckets reserved."""
    mand = sorted(_BUDGET["need"] - _BUDGET["done"] - {skip})
    s = sum(PREP_EST_S[m] for m in mand) + _BUDGET["warm_left"] * _best("warm")
    if a9:
        s += _BUDGET["a9_left"] * _best("a9")
    return _bfactor() * s, mand


def _admit(name, part=None, extra=0.0):
    """Optional work `name` (+ `extra` s, e.g. cz's second warm-up) starts only if predicted to end, with the reserve,
    by PREP_DEADLINE_S; a combined build (part = its mandatory module) also only if, failing at its very end and
    `part` then built alone, prepare is predicted to end by PREP_FAILSAFE_S. One log line per decision."""
    t, f = _bt(), _bfactor()
    own = f * (PREP_EST_S[name] + extra)
    res, mand = _breserve(skip=part)
    end = t + own + res
    ok = not _BUDGET["lean"] and end <= PREP_DEADLINE_S
    msg = (f"{name} at {t:.1f}s: +{own:.1f} +{res:.1f} reserve ({'+'.join(mand) or '-'}, a9 x{_BUDGET['a9_left']}, "
           f"warm x{_BUDGET['warm_left']}) -> {end:.1f} <= {PREP_DEADLINE_S:.0f}")
    if ok and part:
        res2, _ = _breserve(skip=part, a9=False)
        fail = t + f * (PREP_EST_S[name] + PREP_EST_S[part]) + res2
        ok = fail <= PREP_FAILSAFE_S
        msg += f"; late failure + {part} alone -> {fail:.1f} <= {PREP_FAILSAFE_S:.0f}"
    print(f"[budget] {msg}: {'ADMIT' if ok else 'SKIP'}{' (lean)' if _BUDGET['lean'] else ''} f{f:.2f}", flush=True)
    return ok


def _timed(name, fn, *a, parts=()):
    """Run a build; a successful one calibrates the node's speed ratio and marks `parts` (mandatory modules inside a
    combined build) done. Returns fn's result (None = failed)."""
    t0 = time.time()
    out = fn(*a)
    dt = time.time() - t0
    if out is not None:
        _BUDGET["act"] += dt
        _BUDGET["est"] += PREP_EST_S[name]
        _BUDGET["done"].update(parts)
    return out


def _mandatory(name, slot, fn, *a):
    """A mandatory build (the board route) always runs; if it does not fit, all optional work is dropped (lean)."""
    if name not in _BUDGET["need"] or (slot is not None and (slot["mod"] is not None or slot["err"] is not None)):
        _BUDGET["done"].add(name)
        return fn(*a)
    t, f = _bt(), _bfactor()
    own = f * PREP_EST_S[name]
    res, mand = _breserve(skip=name, a9=False)
    end = t + own + res
    if end > PREP_DEADLINE_S:
        _BUDGET["lean"] = True
    print(f"[budget] {name} (mandatory) at {t:.1f}s: +{own:.1f} +{res:.1f} reserve ({'+'.join(mand) or '-'}, warm x"
          f"{_BUDGET['warm_left']}) -> {end:.1f} <= {PREP_DEADLINE_S:.0f}: BUILD"
          f"{', LEAN: all optional work dropped' if _BUDGET['lean'] else ''} f{f:.2f}", flush=True)
    _BUDGET["done"].add(name)
    return _timed(name, fn, *a)


def _optional(name, slot, fn):
    """An optional module (a9 routes only; the board route remains without it): already built / failed, or admitted."""
    if slot["mod"] is not None or slot["err"] is not None:
        return fn()
    return _timed(name, fn) if _admit(name) else None


def _a9_prune(state):
    """An a9 route whose module was not built (skipped / failed) -> its a9_*_fb route if that module exists, else the
    board route (o9i's gate did the same, after generating the shape's synthetic input). Counts the checks left."""
    n = 0
    for b, plan in sorted(state["plans"].items()):
        for key in ("a9_s", "a9_f"):
            while plan.get(key) and state.get(plan[key][0]) is None:
                fb = plan.get(key + "_fb", 0)
                print(f"[budget] a9 T{b}{key[-1]} {plan[key][0]}: module not built -> "
                      f"{fb[0] if fb else 'board route'}", flush=True)
                plan[key] = fb
                plan[key + "_fb"] = 0
            n += bool(plan.get(key))
    _BUDGET.update(a9_left=n, t=None, a9_dts=[])


def _admit_a9(b, layer):
    """One a9 self-check: predicted to end, with the warm-up reserved, by PREP_DEADLINE_S; else its route falls back
    to the board route. The per-check estimate becomes the measured mean once it is larger."""
    now = time.time()
    if _BUDGET["t"] is not None:
        _BUDGET["a9_dts"].append(now - _BUDGET["t"])
    _BUDGET["t"] = now
    t, f = _bt(), _bfactor()
    own = f * _best("a9")
    res = f * _BUDGET["warm_left"] * _best("warm")
    end = t + own + res
    ok = not _BUDGET["lean"] and end <= PREP_DEADLINE_S
    _BUDGET["a9_left"] = max(0, _BUDGET["a9_left"] - 1)
    print(f"[budget] a9 T{b}{layer[0]} at {t:.1f}s: +{own:.1f} +{res:.1f} warm -> {end:.1f} <= {PREP_DEADLINE_S:.0f}: "
          f"{'ADMIT' if ok else 'SKIP'}", flush=True)
    return ok


def _admit_warm(b):
    """One warm-up bucket (the plan vs SAFE_PLAN): predicted to end by PREP_FAILSAFE_S, else not run."""
    now = time.time()
    if _BUDGET["t"] is not None:
        _BUDGET["warm_dts"].append(now - _BUDGET["t"])
    _BUDGET["t"] = now
    t, f = _bt(), _bfactor()
    end = t + f * _best("warm")
    ok = end <= PREP_FAILSAFE_S
    _BUDGET["warm_left"] = max(0, _BUDGET["warm_left"] - 1)
    print(f"[budget] warm T{b} at {t:.1f}s: -> {end:.1f} <= {PREP_FAILSAFE_S:.0f}: "
          f"{'ADMIT' if ok else 'SKIP (board route, unchecked)'}", flush=True)
    return ok


def _board_route(plan):
    """The plan with its optional routes (a9 attention, cuBLASLt, compressed projections) reset to the board route."""
    def plain(v):
        while isinstance(v, tuple) and len(v) == 3 and v[0] in ("lt", "lskc"):
            v = v[2]
        return v

    return dict({k: plain(v) for k, v in plan.items()}, a9_s=0, a9_f=0, a9_s_fb=0, a9_f_fb=0)
'''
src = rep(src, old_build_ok, budget_block)

# ---- 2. cuBLASLt: admitted like every optional build
src = rep(src, '''    if not _build_ok(_LT, "lt", PREP_LT_BUDGET_S):
        return
    mod = _lt_module()
''', '''    if _LT["mod"] is None and _LT["err"] is None and not _admit("lt"):
        return
    mod = _timed("lt", _lt_module)
''')

# ---- 3. a9 gate: per-check admission instead of the 280 s guard
src = rep(src, '''            while plan.get(key):
                if _over_guard():
                    plan[key] = 0
                    lines.append(f"[a9] T{b}{layer[0]}: guard hit, route dropped")
                    break
''', '''            while plan.get(key):
                if not _admit_a9(b, layer):
                    plan[key] = 0
                    lines.append(f"[a9] T{b}{layer[0]}: not admitted (prepare budget), route dropped")
                    break
''')

# ---- 4. warm-up: per-bucket admission
src = rep(src, '''    dev = state["qkv_gate"].device
    lines = []
    for b in BUCKETS:
        batch, q_len = (b, 1) if b <= 64 else (b // 8, 8)
        plan = state["plans"][b]
        for layer, kv in (("sliding", 1.0), ("full", 1.0), ("sliding", 0.5)):
''', '''    dev = state["qkv_gate"].device
    lines = []
    _BUDGET.update(t=None, warm_dts=[])
    for b in BUCKETS:
        batch, q_len = (b, 1) if b <= 64 else (b // 8, 8)
        plan = state["plans"][b]
        if not _admit_warm(b):  # o9j: past the failsafe limit: optional routes -> board route, unchecked
            state["plans"][b] = _board_route(plan)
            lines.append(f"[warm] T{b}: not admitted (prepare budget): board route, unchecked")
            continue
        for layer, kv in (("sliding", 1.0), ("full", 1.0), ("sliding", 0.5)):
''')

# ---- 5. PREP_GUARD_S now serves the (frozen-off) TUNE sweeps only
src = rep(src, '''PREP_GUARD_S = 280.0  # o9i: below the judge's 300 s prepare limit (was 360); the a9 gate drops routes past it
''', '''PREP_GUARD_S = 280.0  # TUNE* sweeps only (off here); o9j: the a9 gate / warm-up use the admission (PREP_DEADLINE_S)
''')

# ---- 6. prepare: mandatory builds first, every build admitted
src = rep(src, '''    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb")
                 if p.get(k)}
    # o9i: two combined builds (C1 + SL2, SL v1 + WV8 + WV9) instead of five; the builders below return them
    if C1_ENABLE and _a9_any and "sl2" in _a9_kinds and torch.cuda.get_device_capability(dev) >= (9, 0):
        _csl2_module()
    if SL_ENABLE and _a9_any and {"wv8", "wv9"} <= _a9_kinds and torch.cuda.get_device_capability(dev) >= (9, 0):
        _swv_module()
    state["c1"] = _c1_module() if C1_ENABLE and torch.cuda.get_device_capability(dev) >= (8, 9) else None
    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None
    state["sl2"] = (_sl2_module() if _a9_any and (TUNE11 or "sl2" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (9, 0) and _build_ok(_SL2, "sl2") else None)
    state["wv8"] = (_wv8_module() if _a9_any and (TUNE11 or "wv8" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (8, 9) and _build_ok(_WV8, "wv8") else None)
    state["wv9"] = (_wv9_module() if _a9_any and "wv9" in _a9_kinds
                    and torch.cuda.get_device_capability(dev) >= (8, 9) and _build_ok(_WV9, "wv9") else None)
    state["ad_cnt"]''', '''    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb")
                 if p.get(k)}
    state["ad_cnt"]''')

src = rep(src, '''    state["ms"] = _ms_setup(weights) if MS_ENABLE else None
    state["lsk"] = _lsk_setup(state)
    state["wT"] = {}
''', '''    # o9j: mandatory builds first (the board route: MS MoE, lsk + boundary kernels, C1, SL v1; they always run), then
    # the optional ones, each admitted against PREP_DEADLINE_S with the remaining mandatory work + a9 + warm-up reserved
    _cc = torch.cuda.get_device_capability(dev)
    _budget_init({"ms": MS_ENABLE, "lsk": LSK_ENABLE and _cc[0] >= 9, "c1": C1_ENABLE and _cc >= (8, 9),
                  "sl": SL_ENABLE and _cc >= (9, 0)})
    state["ms"] = _mandatory("ms", None, _ms_setup, weights) if MS_ENABLE else None
    state["lsk"] = _mandatory("lsk", None, _lsk_setup, state)
    # o9i: two combined builds (C1 + SL2, SL v1 + WV8 + WV9) instead of five; the builders below return them.
    # o9j: each also admitted only if it can fail at its very end and its mandatory part still build alone in time
    if C1_ENABLE and _a9_any and "sl2" in _a9_kinds and _cc >= (9, 0) and _admit("csl2", "c1"):
        _timed("csl2", _csl2_module, parts=("c1",))
    if SL_ENABLE and _a9_any and {"wv8", "wv9"} <= _a9_kinds and _cc >= (9, 0) and _admit("swv", "sl"):
        _timed("swv", _swv_module, parts=("sl",))
    state["c1"] = _mandatory("c1", _C1, _c1_module) if C1_ENABLE and _cc >= (8, 9) else None
    state["sl"] = _mandatory("sl", _SL, _sl_module) if SL_ENABLE and _cc >= (9, 0) else None
    state["sl2"] = (_optional("sl2", _SL2, _sl2_module) if _a9_any and (TUNE11 or "sl2" in _a9_kinds)
                    and _cc >= (9, 0) else None)
    state["wv8"] = (_optional("wv8", _WV8, _wv8_module) if _a9_any and (TUNE11 or "wv8" in _a9_kinds)
                    and _cc >= (8, 9) else None)
    state["wv9"] = (_optional("wv9", _WV9, _wv9_module) if _a9_any and "wv9" in _a9_kinds and _cc >= (8, 9) else None)
    state["wT"] = {}
''')

src = rep(src, '''    _lt_setup(state)
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)
    _warm_plans(state)
''', '''    _a9_prune(state)  # o9j: routes whose module was not built -> their fallback route / the board route (logged)
    _lt_setup(state)
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)
    _BUDGET["a9_left"] = 0
    _warm_plans(state)
''')

src = rep(src, '''                                      for b, p in sorted(state["plans"].items())}), flush=True)
    return state


def kernel_fn(data, state):''', '''                                      for b, p in sorted(state["plans"].items())}), flush=True)
    r = _BUDGET["act"] / _BUDGET["est"] if _BUDGET["est"] else 0.0
    print(f"[budget] prepare done at {_bt():.1f}s (deadline {PREP_DEADLINE_S:.0f}, failsafe {PREP_FAILSAFE_S:.0f}; "
          f"builds at x{r:.2f} of the slow-node estimates, factor {_bfactor():.2f}{', LEAN' if _BUDGET['lean'] else ''})",
          flush=True)
    return state


def kernel_fn(data, state):''')

# ---- 7. o10 lineage: heavier MS (r17 DFL + DF check) / swv (+ merge_t / merge_tu) builds -> larger estimates
if "def _ms_df_check(st):" in src:
    src = rep(src, '"ms": 50.0, "lsk": 22.5,', '"ms": 55.0, "lsk": 22.5,')
if "\n_MT_CU = r" in src:
    src = rep(src, '"csl2": 45.5, "swv": 40.0,', '"csl2": 45.5, "swv": 41.0,')

assert "_build_ok" not in src and "PREP_BUILD_BUDGET_S" not in src and "PREP_LT_BUDGET_S" not in src
open(out_path, "w").write(src)
print(out_path, hashlib.md5(src.encode()).hexdigest())
