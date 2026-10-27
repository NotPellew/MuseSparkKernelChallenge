"""Local (sm_120, WV_EMU) dry run of the r8 lab: import the check file (lab inert on sm_120), then call _lab_r8
explicitly. Timings are emulation numbers (meaningless); checks that the code runs and that correct variants pass."""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
if len(sys.argv) > 2:
    m._R8_PLAN[:] = eval(sys.argv[2])
if len(sys.argv) > 3:
    m._R8_PROF[:] = eval(sys.argv[3])
m._lab_r8(budget=900.0)
