"""Round o9 stage 2: o9i = cand_o9h_frozen.py with a shorter prepare() (no kernel / plan / route change).

O9-10 (714d4becfd0c4a6d) reported prepare_s 294.2 against the judge's 300 s prepare limit (O9-8 o9g 256.7, O9-4 262.8):
every load_inline build costs ~37-42 s on the judge, almost all of it the torch-header host compile (local: SL, WV8,
WV9 18.2-18.7 s each separately, 19.6 s as one module). Changes:
  1. _swv_module(): SL v1 + WV8 + WV9 sources (each unchanged) compiled as ONE extension with the same flags
     (-O3, sm_90a on the judge; locally the WV8 emulation flags, which SL ignores and WV9 shares). The 9 kernels'
     sm_90a SASS is instruction-identical to the separate builds (nvcc 13.4, o9/swv_sass_cmp.log). On success the
     three module slots (_SL / _WV8 / _WV9) point at it and their builders return it; on failure the separate
     builders run as before. Expected: ~-75 s of prepare on the judge (294 -> ~220 s at O9-10's node speed).
  1b. _csl2_module(): C1 + SL v2 (sources unchanged) as one extension for sm_90a (C1 alone was sm_90): C1's 7 kernels'
     SASS is identical for sm_90 / sm_90a and in the combined build, SL v2's 5 likewise (o9/csl2_sass_cmp.log).
     Together: 5 builds -> 2, expected ~-115 s of prepare on the judge (294 -> ~180-190 s at O9-10's node speed).
  2. Optional builds (sl2 / wv8 / wv9: a9 routes only, the board routes remain without them) start only while prepare
     is below PREP_BUILD_BUDGET_S = 185 s (the MoE build ~50 s, lsk ~22 s, cuBLASLt ~14 s, gates and warm-up ~15 s must
     still fit under 300 s); cuBLASLt (cuBLAS remains) only below PREP_LT_BUDGET_S = 245 s. A skipped module drops
     its routes in the a9 gate as a failed build would.
  3. PREP_GUARD_S 360 -> 280 s (the a9 gate drops routes rather than running past the 300 s limit).
usage: python make_o9i.py <cand_o9h_frozen.py> <out.py>
"""
import hashlib
import sys

BASE_MD5 = "8892d4142c11cad2c13d28dd126d88d2"  # cand_o9h_frozen.py (O9-10 714d4becfd0c4a6d 1.684x)

base_path, out_path = sys.argv[1:3]
src = open(base_path).read()
assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base changed"


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


block = '''# ---- o9i: SL v1 + WV8 + WV9 as one extension (prepare time; no kernel change)
_SWV = {"mod": None, "err": None}
PREP_BUILD_BUDGET_S = 185.0  # sl2 / wv8 / wv9 start only below this (MoE + lsk + cuBLASLt + gates must fit in 300 s)
PREP_LT_BUDGET_S = 245.0  # cuBLASLt (~14 s build + checks) starts only below this (a9 gate + warm-up ~15 s follow)


def _swv_module():
    """SL v1, WV8 and WV9 (sources unchanged) compiled as ONE load_inline extension: one torch-header host compile
    instead of three (~37-42 s each on the judge; O9-10's prepare took 294 s of the 300 s limit). Same flags as the
    separate builds (sm_90a: -O3 only; locally WV8's emulation flags, ignored by SL, shared by WV9); the 9 kernels'
    sm_90a SASS is identical to the separate builds'. On success the _SL / _WV8 / _WV9 slots point at it (their
    builders then return it); on failure they stay empty and the separate builds run as before."""
    if _SWV["mod"] is None and _SWV["err"] is None and _SL["mod"] is None and _WV8["mod"] is None \\
            and _WV9["mod"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = _a9_arch()
            if major < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + (
                [] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            cu = _SL_CU + "\\n" + _WV8_CU + "\\n" + _WV9_CU
            tag = _ms_hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"dl_swv_{tag}", cpp_sources=_SL_DECL + "\\n" + _WV8_DECL + "\\n" + _WV9_DECL,
                              cuda_sources=cu, functions=["sl_launch", "sl_clusters", "wv_launch", "wv9_launch",
                                                          "wv9_cfgs"], extra_cuda_cflags=flags, verbose=False)
            _WV9["cfgs"] = set(int(x) for x in mod.wv9_cfgs())
            _SWV["mod"] = _SL["mod"] = _WV8["mod"] = _WV9["mod"] = mod
            print(f"[swv] SL + WV8 + WV9 built as one module in {time.time() - t0:.1f}s "
                  f"({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _SWV["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[swv] combined build failed ({_SWV['err']}); separate builds", flush=True)
    return _SWV["mod"]


_CSL2 = {"mod": None, "err": None}


def _csl2_module():
    """C1 and SL v2 (sources unchanged) compiled as ONE load_inline extension (sm_90a; C1 was built for sm_90 alone:
    its 7 kernels' SASS is identical for sm_90 / sm_90a and in the combined build, as are SL v2's 5). On success the
    _C1 / _SL2 slots point at it; on failure the separate builds run as before."""
    if _CSL2["mod"] is None and _CSL2["err"] is None and _C1["mod"] is None and _SL2["mod"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = _a9_arch()
            if major < 9:
                raise RuntimeError("SL2 needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            cu = _C1_CU + "\\n" + _SL2_CU
            tag = _ms_hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"dl_csl2_{tag}", cpp_sources=_C1_DECL + "\\n" + _SL2_DECL, cuda_sources=cu,
                              functions=["c1_launch", "sl_launch", "sl_clusters"],
                              extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            _CSL2["mod"] = _C1["mod"] = _SL2["mod"] = mod
            print(f"[csl2] C1 + SL2 built as one module in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _CSL2["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[csl2] combined build failed ({_CSL2['err']}); separate builds", flush=True)
    return _CSL2["mod"]


def _build_ok(slot, name, budget=None):
    """An optional module (a9 routes / cuBLASLt; the board routes remain without it) is built only while prepare is
    below its budget; a skipped module drops its routes in the a9 gate (cuBLASLt: cuBLAS stays), like a failed build."""
    budget = PREP_BUILD_BUDGET_S if budget is None else budget
    if slot["mod"] is not None or time.time() - _PREP_T0[0] < budget:
        return True
    print(f"[prep] {name} build skipped at {time.time() - _PREP_T0[0]:.0f}s (budget {budget:.0f}s)", flush=True)
    return False


'''
anchor = "# ============================================================================ round o9d: cuBLASLt with an explicit algorithm"
src = rep(src, anchor, block + anchor)

# ---- prepare: combined builds first; optional builds behind the budget
src = rep(src, '''    state["c1"] = _c1_module() if C1_ENABLE and torch.cuda.get_device_capability(dev) >= (8, 9) else None
    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None
    _a9_any = TUNE11 or any(p.get("a9_s") or p.get("a9_f") for p in DEFAULT_PLANS.values())
    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb")
                 if p.get(k)}
    state["sl2"] = (_sl2_module() if _a9_any and (TUNE11 or "sl2" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (9, 0) else None)
    state["wv8"] = (_wv8_module() if _a9_any and (TUNE11 or "wv8" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (8, 9) else None)
    state["wv9"] = (_wv9_module() if _a9_any and "wv9" in _a9_kinds
                    and torch.cuda.get_device_capability(dev) >= (8, 9) else None)
''', '''    _a9_any = TUNE11 or any(p.get("a9_s") or p.get("a9_f") for p in DEFAULT_PLANS.values())
    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f", "a9_s_fb", "a9_f_fb")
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
''')

# ---- cuBLASLt behind the same budget
src = rep(src, '''    if not LT_FROZEN or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] != 9:
        return
    mod = _lt_module()
''', '''    if not LT_FROZEN or torch.cuda.get_device_capability(state["qkv_gate"].device)[0] != 9:
        return
    if not _build_ok(_LT, "lt", PREP_LT_BUDGET_S):
        return
    mod = _lt_module()
''')

# ---- a9 gate guard below the 300 s prepare limit
src = rep(src, '''PREP_GUARD_S = 360.0  # o9: + sl2 / wv8 builds (~65 s); the a9 gate respects it
''', '''PREP_GUARD_S = 280.0  # o9i: below the judge's 300 s prepare limit (was 360); the a9 gate drops routes past it
''')

open(out_path, "w").write(src)
print(out_path, hashlib.md5(src.encode()).hexdigest())
