"""o13: the layer's r17 MoE block (cand_o10h_frozen.py, the board) vs the r18 block (cand_o10i_frozen.py) on identical inputs:
_ms_moe(x, local ids, weights) for T in the layer's range under normal / skewed / one-hot-expert / all-experts / no-local
routings, eager and CUDA-graph replay (static inputs refilled), same weights (each module repacks them its own way: L11 vs L13).
Reports max relative L2 difference and the fraction of bit-identical outputs; also asserts rdy == 0 afterwards.
usage (under dev/gpurun): python o13/ms_pair_test.py [cand_a cand_b]"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import local_check as lc  # noqa: E402
import reference  # noqa: E402

pa = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_o10h_frozen.py")
pb = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "cand_o10i_frozen.py")
A, B = lc.load_module(pa), lc.load_module(pb)
weights = reference.generate_weights(reference.WEIGHTS_SEED)
wd = {k: v.clone() for k, v in weights.items()}
stA = A._ms_setup(wd)
stB = B._ms_setup({k: v.clone() for k, v in weights.items()})
assert stA is not None and stB is not None
dev = weights["qkv_gate"].device
NE, K, LE = B.N_EXPERTS, B.TOP_K, B.LOCAL_EXPERTS


def routing(T, style, g):
    if style == "normal":
        sc = torch.rand((T, NE), generator=g, device=dev)
    elif style == "skew":
        pop = torch.rand((NE,), generator=g, device=dev) ** 6
        pop[:LE] += torch.rand((LE,), generator=g, device=dev) ** 3
        sc = torch.rand((T, NE), generator=g, device=dev) * 0.3 + pop[None, :]
    elif style == "hot1":   # every token -> the same 8 local experts
        sc = torch.zeros((T, NE), device=dev)
        sc[:, 5:5 + K] = 1.0 + torch.rand((T, K), generator=g, device=dev) * 0.01
    elif style == "hot_single":   # every token -> local expert 3 (+ 7 non-local)
        sc = torch.rand((T, NE), generator=g, device=dev)
        sc[:, LE:] += 2.0
        sc[:, 3] = 10.0
    elif style == "all_local":   # tokens spread over 8 local experts, 24-token skew
        sc = torch.rand((T, NE), generator=g, device=dev)
        sc[:, :LE] += 3.0
    else:  # nolocal
        sc = torch.rand((T, NE), generator=g, device=dev)
        sc[:, :LE] -= 5.0
    ids = sc.topk(K, dim=-1).indices
    lids = torch.where(ids < LE, ids, torch.full_like(ids, -1)).to(torch.int32).contiguous()
    tw = torch.rand((T, K), generator=g, device=dev).float().contiguous()
    return lids, tw


worst, nfail, n = 0.0, 0, 0
for T in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 16, 17, 24, 31, 32, 33, 40, 48, 64, 90, 96, 128, 129, 192, 256, 264):
    for style in ("normal", "skew", "hot1", "hot_single", "all_local", "nolocal"):
        for seed in range(2):
            g = torch.Generator(device=dev).manual_seed(1000 * T + 17 * seed + hash(style) % 97)
            x = (torch.randn((T, 4096), generator=g, device=dev)).to(torch.bfloat16)
            lids, tw = routing(T, style, g)
            ya = A._ms_moe(x, lids, tw, stA)
            yb = B._ms_moe(x, lids, tw, stB)
            torch.cuda.synchronize()
            den = ya.float().norm().clamp(min=1e-20)
            e = float((yb.float() - ya.float()).norm() / den) if float(ya.float().norm()) > 0 else float(yb.float().abs().max())
            same = float((ya == yb).float().mean())
            # graph replay on B with refilled static inputs
            xs, ls, ws = x.clone(), lids.clone(), tw.clone()
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                B._ms_moe(xs, ls, ws, stB)
            torch.cuda.current_stream().wait_stream(s_)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                yg = B._ms_moe(xs, ls, ws, stB)
            xs.copy_(x); ls.copy_(lids); ws.copy_(tw)
            gr.replay()
            torch.cuda.synchronize()
            eg = float((yg.float() - ya.float()).norm() / den) if float(ya.float().norm()) > 0 else float(yg.float().abs().max())
            rdy = int(stB["rdy"].abs().sum()) + int(stA["rdy"].abs().sum())
            n += 1
            bad = not (e < 2e-3 and eg < 2e-3 and rdy == 0 and bool(torch.isfinite(yb).all()))
            nfail += bad
            worst = max(worst, e, eg)
            if bad or style in ("hot_single",) and T in (33, 128):
                print(f"{'BAD ' if bad else 'ok  '} T{T} {style} seed{seed}: r17 vs r18 rel {e:.2e} graph {eg:.2e} bit-identical {same:.4f} rdy {rdy}", flush=True)
            del gr
    print(f"T{T} done (worst so far {worst:.2e})", flush=True)
print(f"{n} cases, {nfail} bad, worst rel diff {worst:.2e}")
sys.exit(1 if nfail else 0)
