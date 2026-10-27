"""Local fsk gate (sm_120 twin): fsk vs the fp32 reference (judge check) and vs the r19 path, eager + graph replay with
fresh inputs. usage: python r21/t_fsk.py <cand.py> [quick]"""
import os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import harness_local as hl
import reference
mod = hl.load_module(sys.argv[1])
quick = len(sys.argv) > 2 and sys.argv[2] == "quick"
KEY = tuple(int(v) for v in os.environ["FSK_KEY"].split(",")) if os.environ.get("FSK_KEY") else tuple(mod.FSK_VARIANTS[0])
mod.FSK_VARIANTS = [KEY]
mod.FSK_TABLE = {1: KEY, 4: KEY, 8: KEY, 16: KEY, 32: KEY}
mod.WS_TABLE = {}
mod.KW_TABLE = {}
W = hl.local_weights()
t0 = time.time()
st = mod.prepare(W)
print(f"[t_fsk] prepare {time.time() - t0:.1f}s fsk={st.get('fsk')}", flush=True)
assert st.get("fsk"), "fsk not enabled"
fails = 0
worst_ref = worst_r19 = 0.0
sizes = [1, 2, 3, 4, 5, 8, 11, 12, 16, 22, 24, 32, 33, 40, 48]
if quick:
    sizes = [1, 4, 8, 16, 32]
for bs in sizes:
    for dist in ("normal", "skewed"):
        for seed in range(2 if quick else 3):
            d = reference.generate_input(bs, "ep8", 900 + 31 * seed + bs, dist=dist)
            x = d["hidden_states"].contiguous()
            ids = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            b = mod._bucket(bs)
            key = st["fsk"].get(b)
            if key is None or not mod._fsk_ok_shape(st, key, bs):
                print(f"[t_fsk] bs{bs} {dist}: no fsk (bucket {b})")
                continue
            got = mod._fsk_run(x, ids, tw, st, key, 0, 32)
            r19 = mod._fused(x, ids, tw, st, mod._pick(st, bs), 0, 32)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(d, got, W)
            ref = reference.ref_kernel(d, W).float()
            e_ref = ((got.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()
            e19 = ((got.float() - r19.float()).norm() / r19.float().norm().clamp_min(1e-30)).item()
            worst_ref, worst_r19 = max(worst_ref, e_ref), max(worst_r19, e19)
            if not ok or e19 > 3e-3:
                fails += 1
                print(f"[t_fsk] FAIL bs{bs} {dist} seed{seed}: {msg} ref {e_ref:.2e} r19 {e19:.2e}", flush=True)
    print(f"[t_fsk] bs{bs} done worst ref {worst_ref:.2e} r19 {worst_r19:.2e}", flush=True)
# graph capture of kernel_fn with fresh inputs copied into static buffers
for bs in ([1, 8, 16, 32] if quick else [1, 4, 8, 16, 24, 32, 33]):
    d0 = reference.generate_input(bs, "ep8", 5)
    sd = {"hidden_states": d0["hidden_states"].clone(), "topk_ids": d0["topk_ids"].clone(),
          "topk_weights": d0["topk_weights"].clone(), "config": d0["config"]}
    for _ in range(2):
        mod.kernel_fn(sd, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = mod.kernel_fn(sd, st)
    for seed in range(4):
        d = reference.generate_input(bs, "ep8", 7000 + seed + bs, dist="normal" if seed % 2 == 0 else "skewed")
        sd["hidden_states"].copy_(d["hidden_states"])
        sd["topk_ids"].copy_(d["topk_ids"])
        sd["topk_weights"].copy_(d["topk_weights"])
        g.replay()
        eager = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        same = torch.equal(gout, eager)
        ok, msg = reference.check_implementation(d, gout.clone(), W)
        if not (same and ok):
            fails += 1
            print(f"[t_fsk] GRAPH FAIL bs{bs} seed{seed}: bitwise={same} {msg}", flush=True)
    print(f"[t_fsk] graph bs{bs} ok", flush=True)
print(f"[t_fsk] {'ALL OK' if fails == 0 else f'{fails} FAILURES'} worst ref {worst_ref:.2e} r19 {worst_r19:.2e}", flush=True)
