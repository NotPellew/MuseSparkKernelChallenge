"""Local (sm_120, WV_EMU) dry run of the r9 lab: import the check file (lab inert on sm_120), swap in emulation
configs and a small context, then call _lab_r9 explicitly. Timings are meaningless; checks that the lab code runs."""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_s = m._synth
m._synth = lambda batch, length, sliding, dev, seed=0, ctx=80000, page=1: _s(batch, length, sliding, dev, seed, ctx=6000, page=page)
m._R9_PLAN[:] = [('fB4', 4, 8, False, [(3, (128, 1, 2, 0, 0)), (3, (64, 3, 2, 1, 256)), (3, (64, 3, 2, 0, 256)), (3, (64, 3, 2, 1, 128)), (3, (64, 3, 2, 1, 320)), (7, (64, 2, 2, 1, 288)), (3, (64, 3, 2, 1, 1024)), (3, (64, 3, 2, 0, 1280))]),
                 ('fB1', 1, 8, False, [(5, (64, 3, 2, 1, 16)), (5, (64, 3, 2, 1, 0)), (5, (64, 3, 2, 1, 64))]),
                 ('sB2', 2, 8, True, [(2, (64, 3, 2, 1, 1552)), (2, (64, 3, 2, 1, 528)), (4, (64, 3, 2, 0, 528)), (2, (128, 1, 2, 0, 528))]),
                 ('sB1', 1, 8, True, [(8, (64, 3, 2, 1, 528)), (4, (64, 3, 2, 1, 528))])]
m._R9_DIAG[:] = [('fB4', 4, (3,), ((64, 3, 1, 0, 1), (64, 3, 4, 0, 1), (64, 3, 1, 0, 2)))]
m._R9_PROF[:] = [('fB4', 4, 3, (64, 3, 1, 1, 8))]
m._lab_r9(budget=900.0)
