"""Compile-only adapter (dev/tools/preflight.py): the ROUND-4 module (../reviewed_r4/out_m0b), LUT build, for the device-code identity check of the round-5 LUT fix. NEVER submit."""
from pathlib import Path
import importlib.util
p = (Path(__file__).resolve().parent / '../reviewed_r4/out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py').resolve()
spec = importlib.util.spec_from_file_location('compile_r4_m0b_lut_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext


def prepare(weights):
    raise RuntimeError("compile-only adapter")


def kernel_fn(data, state):
    raise RuntimeError("compile-only adapter")


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_MRND=1',)
