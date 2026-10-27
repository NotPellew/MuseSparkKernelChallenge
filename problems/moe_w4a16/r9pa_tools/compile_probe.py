import importlib.util, sys, os, time
sys.path.insert(0, "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16")
spec = importlib.util.spec_from_file_location("cand", "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r15_f1.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
# (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)
V = []
for gated in (1, 0):
    xr = 2049 if gated else 18945
    for ks, rb, nt8, minb, ad in ((1, 1, 4, 2, 0), (1, 1, 8, 2, 0), (2, 1, 4, 2, 0), (2, 1, 8, 2, 0), (2, 2, 4, 2, 0), (1, 1, 8, 2, 1), (2, 2, 2, 2, 0)):
        V.append((8, ks, rb, nt8, xr, gated, minb, 0, ad))
mod.VARIANTS[:] = V
t = time.time()
try:
    mod._build_ext()
    print("build ok", time.time() - t)
except Exception as e:
    msg = str(e); i = msg.find("error"); print(msg[max(0, i - 1500): i + 3000])
