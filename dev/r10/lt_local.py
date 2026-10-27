"""Local smoke test of an LT lab / frozen file: prepare (mock libs), print LT lines, check kernel_fn at m 65..256 incl.
the exact bucket m (lt entries) and nearby m, graph replay with fresh inputs. usage: gpurun python lt_local.py <cand.py>"""
import importlib.util, os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference, mock_libs
mock_libs.install()
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if len(sys.argv) > 2:
    mod.LT_BUDGET_S = float(sys.argv[2])
if hasattr(mod, "ZG_TABLE") and not os.environ.get("KEEP_TUNE"):  # exercise zg through the frozen-apply path
    mod.ZG_TUNE = False
    mod.ZG_TABLE = {("unpooler", 128): ("zg", (4, 1, 2, 1)), ("pooler", 128): ("zg", (1, 2, 2, 0)),
                    ("qkv_gate", 128): ("zg", (0, 2, 3, 0)), ("o", 128): ("zg", (5, 1, 2, 1))}
W = reference.generate_weights(4321)
state = mod.prepare({k: v.clone() for k, v in W.items()})
bad = 0
flush = torch.empty(64 * 2**20 // 4, device="cuda")
for layer in ("qkv_gate", "o", "pooler", "unpooler"):
    for m in (65, 100, 127, 128, 129, 200, 255, 256):
        d0 = reference.generate_input(m, layer, seed=7)
        static = {"x": d0["x"].clone(), "config": d0["config"]}
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = mod.kernel_fn(static, state)
        nb = 0
        for r in range(10):
            d = reference.generate_input(m, layer, seed=100 + r, dist="outliers" if r % 3 == 2 else "normal")
            static["x"].copy_(d["x"]); flush.fill_(r); g.replay(); torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, out, W)
            nb += not ok
        b = next(bb for bb in mod.M_BUCKETS if m <= bb)
        print(f"{layer:9s} m={m:3d} {mod._fmt(state['table'][(layer, b)]):40s} 10 replays, {nb} bad", flush=True)
        bad += nb
print("LT_LOCAL ALL OK" if not bad else f"LT_LOCAL {bad} BAD")
