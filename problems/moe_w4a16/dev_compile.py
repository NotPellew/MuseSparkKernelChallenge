import importlib.util, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if len(sys.argv) > 2 and sys.argv[2] == "small":
    mod.VARIANTS[:] = [v for v in mod.VARIANTS if v[:5] in ((8,4,1,1,2),(8,8,1,1,2),(8,2,1,1,2),(8,1,1,2,2),(8,1,2,4,1),(8,1,2,2,1))]
t = time.time()
try:
    mod._build_ext()
    print("build ok", time.time() - t)
except Exception as e:
    msg = str(e)
    i = msg.find("error")
    print(msg[max(0, i - 2000): i + 4000])
