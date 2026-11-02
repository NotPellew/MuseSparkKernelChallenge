# Wrapper: run dev/tools/preflight.py, but during candidate extraction make torch.cuda.is_available() True and run
# threading.Thread.start synchronously, so import-time load_inline builds (keell's _zh_start_builds) are recorded.
import importlib.util, sys, threading
PF = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/tools/preflight.py"
spec = importlib.util.spec_from_file_location("preflight_mod", PF)
pf = importlib.util.module_from_spec(spec); sys.modules["preflight_mod"] = pf; spec.loader.exec_module(pf)
orig_collect = pf.collect_builds
def collect(path, work):
    import torch
    real_avail, real_start = torch.cuda.is_available, threading.Thread.start
    torch.cuda.is_available = lambda: True
    threading.Thread.start = lambda self: self.run()
    try:
        return orig_collect(path, work)
    finally:
        torch.cuda.is_available, threading.Thread.start = real_avail, real_start
pf.collect_builds = collect

sys.exit(pf.main(sys.argv[1:]))
