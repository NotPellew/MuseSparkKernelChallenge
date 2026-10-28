"""np2b trimming input: which v18 Python functions / lines run, and which state entries are read, when np2 calls
v18's kernel_fn for qkv_gate / o / unpooler at every m in 65..256 (after v18's full prepare). Also the CUDA kernels
launched per (layer, m). Writes lab/results/v18_pytrace.json. Lab, dev box.
usage: python3 problems/decode_layer/rebase/lab/v18_pytrace.py"""
import json, os, sys
import torch
from torch.profiler import ProfilerActivity, profile
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(REPO, "problems", "decode_layer"))
import local_check as lc  # noqa: E402
import reference  # noqa: E402
np2 = lc.load_module(os.path.join(REPO, "problems/decode_layer/rebase/cand_vj_np2.py"))
ns = np2._np2_v18_load()
W = reference.generate_weights(reference.WEIGHTS_SEED)
st = ns["prepare"]({k: W[k].detach().clone().contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
torch.cuda.synchronize()
reads = {}


class Rec(dict):
    def __init__(self, d, path):
        super().__init__({k: wrap(v, f"{path}/{k}") for k, v in d.items()})
        self._p = path

    def _log(self, k):
        reads.setdefault(f"{self._p}/{k}", 0)
        reads[f"{self._p}/{k}"] += 1

    def __getitem__(self, k):
        self._log(k)
        return super().__getitem__(k)

    def get(self, k, d=None):
        self._log(k)
        return super().get(k, d)

    def __contains__(self, k):
        self._log(k)
        return super().__contains__(k)


def wrap(v, path):
    if type(v) is dict:
        return Rec(v, path)
    return v


rst = Rec(st, "")
funcs, lines = {}, set()


def tracer(frame, event, arg):
    co = frame.f_code
    if co.co_filename != "<nathen_v18>":
        return tracer
    if event == "call":
        funcs.setdefault(f"{co.co_name}@{co.co_firstlineno}", 0)
        funcs[f"{co.co_name}@{co.co_firstlineno}"] += 1
    elif event == "line":
        lines.add(frame.f_lineno)
    return tracer


per = {}
g = torch.Generator(device="cuda").manual_seed(5)
for layer in ("qkv_gate", "o", "unpooler"):
    w = W[layer]
    for m in range(65, 257):
        x = (torch.randn(m, w.shape[1], generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        data = {"x": x, "config": {"layer": layer, "m": m, "n": w.shape[0], "k": w.shape[1]}}
        f0 = dict(funcs)
        sys.settrace(tracer)
        out = ns["kernel_fn"](data, rst)
        sys.settrace(None)
        torch.cuda.synchronize()
        called = sorted(k for k in funcs if funcs[k] != f0.get(k, 0))
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            ns["kernel_fn"](data, st)
            torch.cuda.synchronize()
        kn = sorted({e.name()[:90] for e in prof.profiler.kineto_results.events()
                     if e.device_type() == torch.autograd.DeviceType.CUDA})
        per[f"{layer}:{m}"] = {"funcs": called, "kernels": kn, "dtype": str(out.dtype), "shape": list(out.shape)}
    print(layer, "done", flush=True)
res = {"funcs": funcs, "lines": sorted(lines), "reads": reads, "per": per,
       "state_top": sorted(st.keys()),
       "v18_keys": sorted(st["v18"].keys()) if isinstance(st.get("v18"), dict) else None}
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "v18_pytrace.json"), "w"), indent=0)
# compact summary: distinct (funcs, kernels) signatures over m
sig = {}
for k, v in per.items():
    layer, m = k.split(":")
    s = (layer, tuple(v["funcs"]), tuple(v["kernels"]))
    sig.setdefault(s, []).append(int(m))
for (layer, fs, ks), ms in sig.items():
    print(f"{layer} m {ms[0]}..{ms[-1]} ({len(ms)}): funcs {list(fs)}\n    kernels {list(ks)}", flush=True)
print("reads:", sorted(reads), flush=True)
print("V18 PYTRACE DONE", flush=True)
