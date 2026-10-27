"""Judge-like replays: kernel_fn captured ONCE per shape as a CUDA graph; every replay gets fresh inputs (new seed,
normal / outliers, probe rows) copied into the static input, a cold L2 (flush read), and a reference check.
usage: gpurun python stress_cz7.py <cand.py> [reps]"""
import importlib.util, os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "dev/r5"))
import reference, mock_libs
mock_libs.install()
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
W = reference.generate_weights(reference.WEIGHTS_SEED)
state = mod.prepare({k: v.clone() for k, v in W.items()})
flush = torch.empty(256 * 2**20 // 4, device="cuda")
shapes = [(l, m) for (l, m), c in state["table"].items() if c[0] == "lskc"]
extra = [("pooler", 2), ("pooler", 4), ("pooler", 12), ("pooler", 24), ("qkv_gate", 2), ("qkv_gate", 5), ("unpooler", 9),
         ("unpooler", 12), ("pooler", 17), ("pooler", 9)]
bad = 0
for layer, m in shapes + extra:
    d0 = reference.generate_input(m, layer, seed=1)
    static = {"x": d0["x"].clone(), "config": d0["config"]}
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mod.kernel_fn(static, state)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(static, state)
    nb, worst = 0, 0.0
    for r in range(reps):
        d = reference.generate_input(m, layer, seed=1000 + r, dist="outliers" if r % 3 == 2 else "normal")
        static["x"].copy_(d["x"])
        flush.sum()
        g.replay()
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(d, out, W)
        nb += not ok
        if not ok and nb <= 2:
            print("  FAIL", layer, m, r, msg)
    bad += nb
    print(f"{layer:<9} m={m:<3} {mod._fmt(state['table'][(layer, next(b for b in mod.M_BUCKETS if m <= b))]):<14} "
          f"{reps} replays, {nb} bad", flush=True)
print("STRESS OK" if not bad else f"STRESS {bad} BAD")
