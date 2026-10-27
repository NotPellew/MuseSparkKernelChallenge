import importlib.util, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if len(sys.argv) > 2 and sys.argv[2] == "small":
    mod.VARIANTS[:] = [v for v in mod.VARIANTS if v[:4] in ((8,4,1,2),(8,8,1,2),(8,2,1,2),(8,1,2,2),(8,1,4,2))]
t = time.time()
ext = mod._build_ext()
print("build", time.time() - t)
for i in range(ext.num_variants()):
    print(i, mod.VARIANTS[i], list(ext.variant_info(i)))
