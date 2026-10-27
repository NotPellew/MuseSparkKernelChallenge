# Opus r4 review: the qk / hy MoE paths of cand_r4_f4.py captured ONCE as a CUDA graph (NaN-poisoned allocations),
# then replayed on edge-case routings (zero hot experts -> empty quack problem, all hot -> empty Marlin side, one expert,
# no local routes, threshold 128/129, judge-like skew), each replay vs the torch reference. Local sm_120: quack runs an
# SM120 config (the H200 SM90 kernel cannot run here); Marlin's per-route rows are a graph-safe torch stand-in.
import sys, os
sys.path.insert(0, '/tmp/qk_site/site-packages')
import nvidia_cutlass_dsl
sys.path.insert(0, os.path.join(nvidia_cutlass_dsl.__path__[0], 'dsl_packages'))
import importlib.util
HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE)
import torch, triton, reference
import torch.nn.functional as F
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
assert M._HAVE.get("quack"), M._Q
from quack.gemm_config import GemmConfig
M._qcfg = lambda c: GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=True,
                               is_dynamic_persistent=True, device_capacity=12)
dev = 'cuda'
E, TOPK, D = M.N_LOCAL, M.TOPK, M.D_EXPERT
weights = reference.generate_weights(reference.WEIGHTS_SEED)
st = {}
st["w13r"], st["w2r"] = weights["w13"].contiguous(), weights["w2"].contiguous()
st["w13s"], st["w2s"] = weights["w13_sf"].contiguous(), weights["w2_sf"].contiguous()
st["gs13"] = (weights["w13_gs"].float() * M.GS_SHIFT).contiguous()
st["gs2"] = (weights["w2_gs"].float() * M.GS_SHIFT).contiguous()
st["post_expert_w"] = weights["post_expert_norm"].to(torch.bfloat16).contiguous()
st["cnt"] = torch.zeros(2 * E, dtype=torch.int32, device=dev)
st["cur"] = torch.zeros(E, dtype=torch.int32, device=dev)
st["deq_cfg"] = M.TUNED[("deq_cfg",)]
st["scratch13"] = torch.empty((E, 2 * D, D), dtype=torch.bfloat16, device=dev)
st["scratch2"] = torch.empty((E, D, D), dtype=torch.bfloat16, device=dev)
st["q_b13"] = st["scratch13"].view(E, 2 * D, D).transpose(1, 2)
st["q_b2"] = st["scratch2"].view(E, D, D).transpose(1, 2)
del weights
torch.cuda.empty_cache()

_MOCK = {}


def _marlin_y_mock(x, topk_w, lid, state):
    """graph-safe stand-in for Marlin's per-route rows (expert global scales applied, BF16 like Marlin)."""
    if "w13" not in _MOCK:
        _MOCK["w13"] = torch.empty((E, 2 * D, D), dtype=torch.bfloat16, device=x.device)
        _MOCK["w2"] = torch.empty((E, D, D), dtype=torch.bfloat16, device=x.device)
        M._dequant(state["w13r"], state["w13s"], _MOCK["w13"])
        M._dequant(state["w2r"], state["w2s"], _MOCK["w2"])
    T = x.shape[0]
    y = torch.zeros((T * TOPK, D), dtype=torch.bfloat16, device=x.device)
    yv = y.view(T, TOPK, D)
    lv = lid.view(T, TOPK)
    for e in range(E):
        h = (x @ _MOCK["w13"][e].T).float() * state["gs13"][e]
        inter = (F.silu(h[:, :D]) * h[:, D:]).to(torch.bfloat16)
        ye = ((inter @ _MOCK["w2"][e].T).float() * state["gs2"][e]).to(torch.bfloat16)
        yv.copy_(torch.where((lv == e)[:, :, None], ye[:, None, :], yv))
    return y


M._marlin_y = _marlin_y_mock
gen = torch.Generator(device=dev).manual_seed(77)


def pattern(kind, T):
    n = T * TOPK
    lv = torch.full((T, TOPK), -1, dtype=torch.int32, device=dev)
    if kind == "judge":  # synthetic skewed routing through the real routing kernel
        lg = M._synth_logits(T, gen, dev, 2.5)
        ids = torch.empty((T, TOPK), dtype=torch.int32, device=dev)
        w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
        lid = torch.empty((n,), dtype=torch.int32, device=dev)
        st["cnt"].zero_()
        M._routing_kernel[(triton.cdiv(T, 16),)](lg, lg, torch.zeros(256, device=dev), ids, w, lid, st["cnt"],
                                                 torch.zeros(1, dtype=torch.int32, device=dev), T, 256,
                                                 M.ROUTER_MULT, M.ROUTE_EPS, TWO=False, NE=256, TOPK_=TOPK, BT=16,
                                                 NL=E, num_warps=4)
        return lid
    if kind == "none":
        return lv.view(-1)
    if kind == "one":
        lv[:, 0] = 7
    elif kind == "uniform_cold":  # every expert <= 128 routes (no hot expert -> empty quack problem)
        k = min(T * TOPK, E * 120)
        r = torch.arange(k, device=dev)
        lv.view(-1)[r] = (r % E).int()
    elif kind == "all_hot":  # every touched expert > 128 routes (empty Marlin side)
        lv[:, 0] = (torch.arange(T, device=dev) % 4).int()
        lv[:, 1] = 4 + (torch.arange(T, device=dev) % 4).int()
    elif kind == "thr":
        lv[:128, 0] = 3
        lv[:129, 1] = 4
        lv[:5, 2] = 9
        lv[200:500, 3] = 11
    elif kind == "dense":  # every route local, all 32 experts
        lv.copy_((torch.arange(T * TOPK, device=dev) % E).int().view(T, TOPK))
    # one expert per (token, slot) at most once per token is what routing guarantees; keep it so
    return lv.view(-1).contiguous()


def run_case(T, choice, kinds, reps_each=2):
    x = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
    w = torch.empty((T, TOPK), dtype=torch.float32, device=dev)
    lid = torch.empty((T * TOPK,), dtype=torch.int32, device=dev)
    cnt_src = torch.zeros(2 * E, dtype=torch.int32, device=dev)

    def fill(kind):
        x.copy_(torch.randn((T, D), generator=gen, device=dev).to(torch.bfloat16))
        ww = torch.rand((T, TOPK), generator=gen, device=dev) + 0.05
        w.copy_(ww / ww.sum(-1, keepdim=True))
        lid.copy_(pattern(kind, T))
        cnt_src.zero_()
        cnt_src[:E] = torch.bincount(lid[lid >= 0].long(), minlength=E).int()

    fill("judge")
    _empty, _empty_like = torch.empty, torch.empty_like

    def poison(t):
        if t.dtype.is_floating_point:
            t.fill_(float("nan"))
        elif t.dtype in (torch.int32, torch.int64):
            t.fill_(-123456)
        return t
    torch.empty = lambda *a, **k: poison(_empty(*a, **k))
    torch.empty_like = lambda *a, **k: poison(_empty_like(*a, **k))
    try:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            st["cnt"].copy_(cnt_src)
            M._moe_ours(x, w, lid, st, choice)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            st["cnt"].copy_(cnt_src)
            out = M._moe_ours(x, w, lid, st, choice)
    finally:
        torch.empty, torch.empty_like = _empty, _empty_like
    bad = 0
    for kind in kinds:
        for rep in range(reps_each):
            fill(kind)
            gph.replay(); torch.cuda.synchronize()
            ref = M._moe_reference(x, w, lid, st)
            fin = bool(torch.isfinite(out.float()).all())
            rn = float(ref.float().norm())
            err = float((out.float() - ref.float()).norm() / rn) if rn > 0 else float(out.float().abs().max())
            c = cnt_src[:E]
            ok = fin and err < 2e-2
            bad += 0 if ok else 1
            print(f"T={T} {choice[0]} {kind:12s} rep{rep}: hot(>128)={int((c > 128).sum())} touched={int((c > 0).sum())} "
                  f"local={int(c.sum())} max={int(c.max())} err={err:.1e} finite={fin} -> {'ok' if ok else 'BAD'}", flush=True)
    del gph, out
    torch.cuda.empty_cache()
    return bad


HY = M.TUNED[("moe", 3012)]
QK = M.TUNED[("moe", 16384)]
bad = 0
bad += run_case(1600, HY, ("judge", "uniform_cold", "all_hot", "one", "none", "thr", "dense", "judge"))
_MOCK.clear(); torch.cuda.empty_cache()
bad += run_case(7100, QK, ("judge", "none", "one", "dense", "uniform_cold", "judge"), reps_each=1)
print("BAD", bad)
