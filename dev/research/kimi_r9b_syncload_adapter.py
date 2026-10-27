import os
import sys

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
AD = os.path.join(ROOT, "problems", "attention_decode")
sys.path.insert(0, AD)
from harness_ad import load_module

_m = load_module(os.path.join(AD, "cand_r9_frozen_b.py"))
_m._WV9_CU = "#define WV9_SYNC_LOAD\n" + _m._WV9_CU
_m._WV9 = {"mod": None, "err": None}
_synth = _m._synth
_self_check = _m._self_check
_wv9_module = _m._wv9_module


def _run_wv9(data, ns, c):
    return _m._run_wv9(data, (ns, c))
