"""T=16384 (or any big T) diagnosis of a forced MoE plan on REAL judge-like inputs (reference.generate_input),
eager and graph-replayed with fresh inputs: the MoE output vs the candidate's torch MoE reference on the very same
(x, topk_w, lid), then (optional) the full reference check.

usage: flock /tmp/okc_gpu.lock .venv-judge/bin/python problems/prefill_layer/tests/test_big16k.py <cand.py> \
          "<moe choice repr>" [--router-seed N] [--q-len 16384] [--ctx 0] [--layer full] [--full] [--replay]
"""
import argparse
import ast
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cand")
ap.add_argument("choice")
ap.add_argument("--router-seed", type=int, default=None)
ap.add_argument("--q-len", type=int, default=16384)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--ctx", type=int, default=0)
ap.add_argument("--layer", default="full")
ap.add_argument("--full", action="store_true")
ap.add_argument("--replay", action="store_true")
ap.add_argument("--seed", type=int, default=100)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, args.cand))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.TUNE = False
M.ATTN_CASES = ()  # skip prepare's compile warmup
choice = ast.literal_eval(args.choice)
weights = reference.generate_weights(reference.WEIGHTS_SEED, router_seed=args.router_seed)
state = M.prepare({k: v.clone() for k, v in weights.items()})
T = args.batch * args.q_len
state["tuned"][("moe", M._t_bucket(T))] = choice
if choice[0] in ("deq", "gmm") and "scratch13" not in state:
    state["scratch13"] = torch.empty((32, 8192, 4096), dtype=torch.bfloat16, device="cuda")
    state["scratch2"] = torch.empty((32, 4096, 4096), dtype=torch.bfloat16, device="cuda")

case = dict(batch=args.batch, ctx=args.ctx, layer=args.layer, q_len=args.q_len, page=1, dist="soft")
rec = {}
orig = M._moe_ours


def hooked(x, topk_w, lid, st, ch):
    out = orig(x, topk_w, lid, st, ch)
    if not torch.cuda.is_current_stream_capturing():
        rec["io"] = (x.clone(), topk_w.clone(), lid.clone(), out.clone())
    else:
        rec["gio"] = (x, topk_w, lid, out)
    return out


M._moe_ours = hooked


def make(seed):
    c = {**case, "seed": seed}
    c["local_start"] = reference.case_fields(c, weights)["local_start"]
    return reference.generate_input(**c)


def moe_cmp(tag, x, w, lid, out):
    lidv = lid.view(-1, 8)
    cnt = torch.bincount(lidv[lidv >= 0].long(), minlength=32)
    ref = M._moe_reference(x, w, lid, state)
    err = M._rel(out, ref)
    rows = ((out.float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1).clamp(min=1e-6))
    bad = (rows > 0.05).nonzero().squeeze(1)
    print(f"{tag}: moe rel err {err:.3e}  local routes {int(cnt.sum())} max/expert {int(cnt.max())} "
          f"nonzero experts {int((cnt > 0).sum())}  bad rows {bad.numel()} first {bad[:8].tolist()}", flush=True)
    if bad.numel():
        badexp = torch.bincount(lidv[bad][lidv[bad] >= 0].long(), minlength=32)
        print("   experts of bad rows:", badexp.tolist(), "\n   counts:", cnt.tolist(), flush=True)
    del ref


data = make(args.seed)
out = M.kernel_fn(data, state)
torch.cuda.synchronize()
moe_cmp("eager", *rec["io"])
rec.pop("io")
if args.full:
    raw = reference.collect(data, out)
    del out
    torch.cuda.empty_cache()
    ok, msg = reference.check_implementation(data, raw, weights)
    print("eager full check", "PASS" if ok else "FAIL", msg[:200], flush=True)
    del raw
    torch.cuda.empty_cache()
if args.replay:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        M.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    rec.pop("io", None)
    torch.cuda.empty_cache()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = M.kernel_fn(data, state)
    torch.cuda.synchronize()
    for rep in range(2):
        fresh = make(200 + rep)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                data[k].copy_(v)
        del fresh
        g.replay()
        torch.cuda.synchronize()
        x, w, lid, o = rec["gio"]
        moe_cmp(f"replay {rep}", x, w, lid, o)
        if args.full:
            raw = reference.collect(data, gout)
            ok, msg = reference.check_implementation(data, raw, weights)
            print(f"replay {rep} full check", "PASS" if ok else "FAIL", msg[:200], flush=True)
            del raw
            torch.cuda.empty_cache()
print("done", flush=True)
