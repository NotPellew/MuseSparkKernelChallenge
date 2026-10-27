import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("lab", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m._IMPORT_T0 = time.time()
m._lab12b(only=sys.argv[2:] or None, deadline=1e9, reps_scale=0.05)
