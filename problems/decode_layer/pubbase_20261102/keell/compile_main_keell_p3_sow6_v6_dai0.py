"""Compile-only adapter for dev/tools/preflight.py: builds ONLY the WGS main MoE module (MOE_DEFINES + PRMT + SC6 + OKC_WGSDAI=0) of
keell/cand_keell_p3_sow6_v6.py through that file's own _ma_ext, in the preflight's moe_tiny slot. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_keell_p3_sow6_v6.py')
spec = importlib.util.spec_from_file_location('compile_main_keell_p3_sow6_v6_dai0_pf', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@mainpf',) + tuple(m.MOE_DEFINES) + ('-DOKC_PRMTSC=1', '-DOKC_SC6W=1', '-DOKC_WGSDAI=0')


def _moe_build(defines):
    assert defines and defines[0] == '@mainpf'
    return m._ma_ext(tuple(defines[1:]))


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
