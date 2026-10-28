"""np2b's trimmed plain v18 vs np2's embedded (compressed) v18, functionally: both prepared in this process, then for
qkv_gate / o / unpooler at every m in 65..256 the same input through both kernel_fns: outputs must be bitwise equal
and the launched CUDA kernels the same. Lab, dev box.
usage: python3 problems/decode_layer/rebase/lab/np2b_v18_equiv.py"""
import os, sys, time
import torch
from torch.profiler import ProfilerActivity, profile
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
R = os.path.join(REPO, "problems/decode_layer/rebase")
W = reference.generate_weights(reference.WEIGHTS_SEED)
w5 = lambda: {k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
fns = {}
for tag, path in (("np2", "cand_vj_np2.py"), ("np2b", "cand_vj_np2b.py")):
    m_ = lc.load_module(os.path.join(R, path))
    ns = m_._np2_v18_load()
    t0 = time.time()
    s = ns["prepare"](w5())
    torch.cuda.synchronize()
    print(f"{tag}: v18 prepare {time.time() - t0:.1f}s", flush=True)
    fns[tag] = (ns["kernel_fn"], s)
if "v14_qkv" in fns["np2b"][1]:
    st = fns["np2b"][1]
    print("np2b state:", sorted(st), "lt configs", sorted(st["new_lt"].get("configs", {})),
          "qkv routes", st["v14_qkv"].get("routes"), "olayer", st["olayer"].get("enabled"), "v10", bool(st["v10_tune"]), flush=True)


def kern(fn, s, data):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(data, s)
        torch.cuda.synchronize()
    return tuple(sorted({e.name() for e in prof.profiler.kineto_results.events()
                         if e.device_type() == torch.autograd.DeviceType.CUDA}))


g = torch.Generator(device="cuda").manual_seed(11)
bad, sig = 0, {}
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in range(65, 257):
        x = (torch.randn(m, w.shape[1], generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        data = {"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}
        oa = fns["np2"][0](data, fns["np2"][1])
        ob = fns["np2b"][0](data, fns["np2b"][1])
        torch.cuda.synchronize()
        ka, kb = kern(*fns["np2"], data), kern(*fns["np2b"], data)
        same = oa.dtype == ob.dtype and oa.shape == ob.shape and torch.equal(oa, ob)
        if not same or ka != kb:
            bad += 1
            print(f"DIFF {layer} m={m}: equal {same} kernels np2 {ka} np2b {kb}", flush=True)
        sig.setdefault((layer, ka), []).append(m)
for (layer, ks), ms in sig.items():
    short = [k[:60] for k in ks]
    print(f"{layer:9s} m {ms[0]}..{ms[-1]} ({len(ms)} m): {short}", flush=True)
print("NP2B V18 EQUIV", "ALL OK (bitwise equal, same kernels, 3 x 192 shapes)" if bad == 0 else f"{bad} DIFF", flush=True)
