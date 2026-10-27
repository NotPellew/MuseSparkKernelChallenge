# appended to mk_r10.py logic via exec: --admit
ADMIT_BLOCK = '''

# r10 --admit: prepare-time admission (orchestrator 05:25 UTC, Kimi's decode o9i blocker): every load_inline build
# starts only if elapsed + 1.35 x its slow-node estimate fits a 270 s deadline (the judge's prepare limit is 300 s on
# the problems that have one; nodes vary +-12-15%); a combined build that fails LATE is charged in full. Mandatory
# first: M1 (C1 + SL + WV) or its separate builds, then M2 (WV8 + WV9 + merges) or its separate builds. A skipped build
# marks its slot as failed (its routes fall back exactly as for a failed build; no lazy build later).
_BUILD_EST = {"m1": 49.0, "c1": 46.0, "sl": 40.0, "wv": 38.0, "m2": 40.0, "wv8": 38.0, "wv9": 40.0}  # s, slow node
_PREP_DEADLINE_S = 270.0


def _admit(name, slot):
    if slot["mod"] is not None or slot["err"] is not None:
        return True  # already built (or the combined build serves it) / already failed: the builder returns at once
    el = time.time() - _IMPORT_T0
    if el + 1.35 * _BUILD_EST[name] <= _PREP_DEADLINE_S:
        return True
    slot["err"] = f"skipped at {el:.0f}s (prepare budget {_PREP_DEADLINE_S:.0f}s)"
    print(f"[prep] {name} build {slot['err']}", flush=True)
    return False
'''
OLD_INIT = '''    if torch.cuda.get_device_capability(dev) >= (9, 0):
        _m1_module()  # r10: C1 + SL + WV as one build
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _m2_module()  # r10: WV8 + WV9 + merge_t as one build
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _c1_module()  # build (or load) the CUDA kernels now, never inside a timed or captured call
    if torch.cuda.get_device_capability(dev)[0] >= 9:
        _sl_module()
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _wv_module()  # wgmma on sm_90a; elsewhere the mma.sync emulation (local testing)
        _wv8_module()  # r8 WV8 variants (full verify), same emulation path locally
        _wv9_module()  # r9 WV9 (verify), same emulation path locally
'''
NEW_INIT = '''    # build (or load) the CUDA kernels now, never inside a timed or captured call; r10: combined builds, each build
    # admitted against the prepare budget (_admit), mandatory first (M1 or C1 / SL / WV, then M2 or WV8 / WV9)
    cap = torch.cuda.get_device_capability(dev)
    if cap >= (9, 0) and _admit("m1", _M1):
        _m1_module()  # C1 + SL + WV as one build
    if cap >= (8, 9) and _admit("c1", _C1):
        _c1_module()  # separately only if M1 failed (else it returns M1)
    if cap[0] >= 9 and _admit("sl", _SL):
        _sl_module()
    if cap >= (8, 9) and _admit("wv", _WV):
        _wv_module()  # wgmma on sm_90a; elsewhere the mma.sync emulation (local testing)
    if cap >= (8, 9) and _admit("m2", _M2):
        _m2_module()  # WV8 + WV9 + merge_t / merge_tu as one build
    if cap >= (8, 9) and _admit("wv8", _WV8):
        _wv8_module()  # r8 WV8 variants (full verify), same emulation path locally
    if cap >= (8, 9) and _admit("wv9", _WV9):
        _wv9_module()  # r9 WV9 (verify), same emulation path locally
'''
