"""T=16384 MoE-path diagnosis on judge-like inputs (reference.generate_input + case_fields), eager and graph
replays with fresh inputs (inputs generated up front and parked on the CPU to save GPU memory).
usage: dev/gpurun .venv-judge/bin/python problems/prefill_layer/tests/test_big16k_r2.py <cand.py> "<moe choice>"
       [--q-len 16384] [--ctx 0] [--layer full] [--reps 2] [--router-seed N]"""
import argparse, ast, importlib.util, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch
import reference

ap = argparse.ArgumentParser()
ap.add_argument("cand"); ap.add_argument("choice")
ap.add_argument("--q-len", type=int, default=16384); ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--ctx", type=int, default=0); ap.add_argument("--layer", default="full")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--router-seed", type=int, default=None)
args = ap.parse_args()
weights = reference.generate_weights(reference.WEIGHTS_SEED, router_seed=args.router_seed)
case = dict(batch=args.batch, ctx=args.ctx, layer=args.layer, q_len=args.q_len, page=1, dist="soft")

def make(seed):
    c = {**case, "seed": seed}
    with torch.no_grad():
        c["local_start"] = reference.case_fields(c, weights)["local_start"]
    d = reference.generate_input(**c)
    torch.cuda.empty_cache()
    return {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}

inputs = [make(100 + 100 * i) for i in range(args.reps + 1)]
print("local_starts", [int(d["local_start"]) for d in inputs], flush=True)
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, args.cand))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.TUNE = False
M.ATTN_CASES = ()
choice = ast.literal_eval(args.choice)
state = M.prepare({k: v.clone() for k, v in weights.items()})
del weights
torch.cuda.empty_cache()
T = args.batch * args.q_len
state["tuned"][("moe", M._t_bucket(T))] = choice
if choice[0] in ("deq", "gmm") and "scratch13" not in state:
    state["scratch13"] = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device="cuda")
    state["scratch2"] = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device="cuda")
rec = {}
orig = M._moe_ours
def hooked(x, topk_w, lid, st, ch):
    out = orig(x, topk_w, lid, st, ch)
    rec["io"] = (x, topk_w, lid, out)
    return out
M._moe_ours = hooked

def moe_cmp(tag):
    x, w, lid, out = rec["io"]
    lidv = lid.view(-1, 8)
    cnt = torch.bincount(lidv[lidv >= 0].long(), minlength=32)
    ref = M._moe_reference(x, w, lid, state)
    err = M._rel(out, ref)
    rows = ((out.float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1).clamp(min=1e-6))
    bad = (rows > 0.05).nonzero().squeeze(1)
    print(f"{tag}: moe rel err {err:.3e} routes {int(cnt.sum())} max/expert {int(cnt.max())} nz {int((cnt > 0).sum())}"
          f" bad rows {bad.numel()} first {bad[:8].tolist()} cnt_state {state['cnt'][:32].sum().item()}", flush=True)
    if bad.numel():
        badexp = torch.bincount(lidv[bad][lidv[bad] >= 0].long(), minlength=32)
        print("   experts of bad rows:", badexp.tolist(), "\n   counts:", cnt.tolist(), flush=True)
    del ref

data = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in inputs[0].items()}
out = M.kernel_fn(data, state); torch.cuda.synchronize(); moe_cmp("eager"); del out
rec.clear(); torch.cuda.empty_cache()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    M.kernel_fn(data, state)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
rec.clear(); torch.cuda.empty_cache()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    gout = M.kernel_fn(data, state)
torch.cuda.synchronize()
for rep in range(args.reps + 1):
    src = inputs[(rep + 1) % len(inputs)]
    for k, v in src.items():
        if isinstance(v, torch.Tensor):
            data[k].copy_(v)
    g.replay(); torch.cuda.synchronize()
    moe_cmp(f"replay {rep} ls={int(src['local_start'])}")
print("done", flush=True)
