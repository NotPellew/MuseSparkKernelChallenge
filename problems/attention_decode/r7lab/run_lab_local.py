"""Local (sm_120, WV_EMU) dry run of the r7 lab code path: import the check file (lab inert on sm_120), then call
_lab_r7 explicitly. Timings are emulation numbers (meaningless); this checks that the code runs and self-checks pass."""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("lab", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m._lab_r7(budget=600.0)
