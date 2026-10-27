"""compute-sanitizer driver: lskc configs (S = 1 and cluster S > 1, every NB, exceptions present) on real weights."""
import importlib.util, os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import reference
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod._set_smem_caps(); mod._lsk_build()
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = {"lc": {}}
for l in ("o", "unpooler"):
    st[l] = W[l]; st["lc"][l] = mod._lskc_pack(W[l])[0]
cfgs = [(130, 3), (132, 6), (133, 3), (135, 2), (137, 3), (138, 6), (100, 1), (100, 4), (101, 2), (102, 2), (103, 2), (104, 1), (105, 1), (105, 4), (106, 2), (107, 1), (108, 2),
        (116, 1), (117, 2), (120, 8), (123, 2), (109, 1)]
n_run = 0
for l, n in (("o", 8192), ("unpooler", 1024)):
    k = W[l].shape[1]
    for var, s in cfgs:
        nb, rbw, d = mod.LSKC_VARS[var]
        if mod._lskc_exc(st["lc"][l], rbw * 16, s) is None:
            continue
        for m in (1, nb * 8 - 1, nb * 8 + 3):
            if not mod._lskc_ok(m, n, k, (var, s, 1, 0)):
                continue
            x = torch.randn((m, k), device="cuda").bfloat16()
            try:
                o = mod._run(("lskc", (var, s, s & 1, 0)), l, x, n, st)
                torch.cuda.synchronize()
                n_run += 1
            except RuntimeError as e:
                print("skip", l, var, s, m, str(e)[:60])
print("ran", n_run)
