"""NEVER-SUBMIT. Run a python script with concurrent.futures pools forced to 1 worker, so a candidate's parallel
load_inline builds compile one at a time (4 concurrent nvcc builds of c1b exceed the 14G okc.slice).
Does not edit the candidate; only the process-wide ThreadPoolExecutor default changes.
usage: dev/gpurun .venv-judge/bin/python dev/canaries/serial_build.py SCRIPT [args...]"""
import concurrent.futures as cf, runpy, sys, os
_TPE = cf.ThreadPoolExecutor
class _Serial(_TPE):
    def __init__(self, max_workers=None, *a, **k):
        super().__init__(1, *a, **k)
cf.ThreadPoolExecutor = _Serial
os.environ.setdefault("MAX_JOBS", "2")
script = sys.argv[1]; sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
