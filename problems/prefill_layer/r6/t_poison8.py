import sys, os
sys.path.insert(0, '/tmp/qk_site/site-packages')
import nvidia_cutlass_dsl
sys.path.insert(0, os.path.join(nvidia_cutlass_dsl.__path__[0], 'dsl_packages'))
import os, sys, importlib.util
HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE); sys.path.insert(0, HERE + '/tests')
import torch, reference, dev_harness as H
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
def fake_fa3(q, k_cache, v_cache, page_table=None, cache_seqlens=None, cu_seqlens_q=None, max_seqlen_q=None,
             softmax_scale=None, causal=True, window_size=(-1, -1), scheduler_metadata=None, num_splits=0,
             pack_gqa=None, k_descale=None, v_descale=None):
    """Graph-capturable stand-in with FA3's semantics (bottom-right causal, window (left, 0))."""
    assert num_splits in (0, 1, 2, 3, 4, 8) and pack_gqa in (None, True, False)
    B = cu_seqlens_q.shape[0] - 1
    L = max_seqlen_q
    hq, d = q.shape[1], q.shape[2]
    hkv = k_cache.shape[-2]
    if page_table is None:
        S = k_cache.shape[1]
        kf = k_cache.reshape(B * S, hkv, d)
        vf = v_cache.reshape(B * S, hkv, d)
    else:
        page = k_cache.shape[1]
        S = page_table.shape[1] * page
        kf = k_cache.reshape(-1, hkv, d)
        vf = v_cache.reshape(-1, hkv, d)
    t = torch.arange(S, device=q.device)
    out = torch.empty((B * L, hq, d), dtype=torch.bfloat16, device=q.device)
    ks = k_descale[0, 0] if k_descale is not None else 1.0
    vs = v_descale[0, 0] if v_descale is not None else 1.0
    for b in range(B):
        if page_table is None:
            rows = b * S + t
        else:
            rows = page_table[b].long().clamp(min=0)[t // page] * page + t % page
        keys = kf[rows].float() * ks
        vals = vf[rows].float() * vs
        qpos = cache_seqlens[b].long() - L + torch.arange(L, device=q.device)
        vis = t[None, :] <= qpos[:, None]
        if window_size[0] >= 0:
            vis &= t[None, :] >= qpos[:, None] - window_size[0]
        qq = q[b * L:(b + 1) * L].view(L, hkv, hq // hkv, d).float()
        for c0 in range(0, L, 512):
            c1 = min(L, c0 + 512)
            att = torch.einsum("lkgd,skd->lkgs", qq[c0:c1], keys) * softmax_scale
            att = att.masked_fill(~vis[c0:c1, None, None, :], float("-inf")).softmax(-1)
            out[b * L + c0:b * L + c1] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(c1 - c0, hq, d).to(torch.bfloat16)
    return out



M._fa3 = fake_fa3
M._HAVE["fa3"] = True
M._HAVE["marlin"] = True
M._marlin_bank = lambda weights: {"mock": True}
def _marlin_standin(x, w, lid, state, bsm=None):
    c = state["cnt"]
    c.zero_()
    c[:M.N_LOCAL].scatter_add_(0, lid.clamp(min=0).long(), (lid >= 0).int())
    cfg = (32, 128, 64, 1, 4, 2, 1) if bsm is None else (bsm, 128, 64, 1, 4, 2, 1)
    return M._moe_ours(x, w, lid, state, ("tri", cfg, cfg, 0, 0))
M._moe_marlin = _marlin_standin
if os.environ.get("SHRINK", "1") == "1":
    for k, v in list(M.TUNED.items()):
        if k[0] == "moe" and v[0] in ("deq", "tri"):
            M.TUNED[k] = (v[0],) + tuple(c[:1] + (min(c[1], 128), c[2], c[3], min(c[4], 4), 2) + c[6:] if c[0] <= 64 else
                                         (64, min(c[1], 128), 64, c[3], 4, 2) + c[6:] for c in v[1:3]) + v[3:]
M.VALIDATE_T = int(os.environ.get("VALIDATE_T", "16384"))
from quack.gemm_config import GemmConfig
M._qcfg = lambda c: GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=True, is_dynamic_persistent=True, device_capacity=12)
print("quack have", M._HAVE.get("quack"), M._Q)

M.LAB = False
for k, v in list(M.FALLBACK.items()):
    if v[0] not in ("deq", "tri"): continue
    M.FALLBACK[k] = (v[0],) + tuple(c[:1] + (min(c[1], 128), c[2], c[3], min(c[4], 4), 2) + c[6:] if c[0] <= 64 else
                                    (64, min(c[1], 128), 64, c[3], 4, 2) + c[6:] for c in v[1:3]) + v[3:]
print("TUNED", {k: v for k, v in M.TUNED.items() if k[0] == "moe"})
_MOCK = {}
def _marlin_y_mock(x, topk_w, lid, state):
    """graph-capturable stand-in for Marlin's per-route rows: every expert on every token, rows picked by lid"""
    import torch.nn.functional as F
    if "w13" not in _MOCK:
        _MOCK["w13"] = torch.empty((M.N_LOCAL, 2 * M.D_EXPERT, M.D_EXPERT), dtype=torch.bfloat16, device=x.device)
        _MOCK["w2"] = torch.empty((M.N_LOCAL, M.D_EXPERT, M.D_EXPERT), dtype=torch.bfloat16, device=x.device)
        M._dequant(state["w13r"], state["w13s"], _MOCK["w13"])
        M._dequant(state["w2r"], state["w2s"], _MOCK["w2"])
    T = x.shape[0]
    y = torch.zeros((T * M.TOPK, M.D_EXPERT), dtype=torch.bfloat16, device=x.device)
    yv = y.view(T, M.TOPK, M.D_EXPERT)
    lv = lid.view(T, M.TOPK)
    for e in range(M.N_LOCAL):
        h = (x @ _MOCK["w13"][e].T).float() * state["gs13"][e]
        inter = (F.silu(h[:, :M.D_EXPERT]) * h[:, M.D_EXPERT:]).to(torch.bfloat16)
        ye = ((inter @ _MOCK["w2"][e].T).float() * state["gs2"][e]).to(torch.bfloat16)
        yv.copy_(torch.where((lv == e)[:, :, None], ye[:, None, :], yv))
    return y
M._marlin_y = _marlin_y_mock


THR = int(os.environ.get("THR", "0"))
if THR:
    for k, v in list(M.TUNED.items()):
        if k[0] == "moe" and v[0] == "hf":
            M.TUNED[k] = (v[0], THR) + tuple(v[2:])
    print("TUNED override", {k: v for k, v in M.TUNED.items() if k[0] == "moe"}, flush=True)
if os.environ.get("NO16K") == "1":
    M.ATTN_CASES = tuple(c for c in M.ATTN_CASES if c[3] * c[0] < 16384)
    M.TUNED.pop(("moe", 16384), None)
import time
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
print("plan moe", {k: v for k, v in state["tuned"].items() if k[0] == "moe"}, flush=True)
# NaN-poison every torch.empty/empty_like the layer allocates (the fill is captured, so it runs on every replay)
_empty, _empty_like = torch.empty, torch.empty_like
def _poison(t):
    if t.dtype.is_floating_point and t.dtype not in (torch.float8_e4m3fn,):
        t.fill_(float("nan"))
    elif t.dtype in (torch.int32, torch.int64):
        t.fill_(-123456)
    return t
def p_empty(*a, **k):
    return _poison(_empty(*a, **k))
def p_empty_like(*a, **k):
    return _poison(_empty_like(*a, **k))
N = int(os.environ.get("NREP", "100"))
cases = [dict(batch=1, ctx=300, layer="full", q_len=753, page=1, dist="soft"),
         dict(batch=4, ctx=2000, layer="sliding", q_len=753, page=1, dist="soft"),
         dict(batch=1, ctx=1000, layer="sliding", q_len=1000, page=1, dist="soft"),
         dict(batch=1, ctx=500, layer="full", q_len=1506, page=1, dist="soft"),
         dict(batch=2, ctx=1000, layer="full", q_len=1506, page=1, dist="soft"),
         dict(batch=3, ctx=500, layer="sliding", q_len=600, page=64, dist="outliers"),
         dict(batch=1, ctx=4096, layer="sliding", q_len=300, page=1, dist="soft"),
         dict(batch=1, ctx=100, layer="full", q_len=1, page=1, dist="soft"),
         dict(batch=1, ctx=100, layer="full", q_len=8, page=1, dist="soft"),
         dict(batch=2, ctx=100, layer="sliding", q_len=64, page=1, dist="soft"),
         dict(batch=1, ctx=0, layer="full", q_len=4096, page=1, dist="soft")]
cases += [dict(batch=1, ctx=0, layer="full", q_len=8192, page=1, dist="soft"),
          dict(batch=3, ctx=500, layer="sliding", q_len=2000, page=64, dist="outliers"),
          dict(batch=1, ctx=1000, layer="sliding", q_len=5000, page=1, dist="soft")]
SEL = os.environ.get("CASES")
if SEL:
    cases = [cases[int(i)] for i in SEL.split(",")]
for ci, case in enumerate(cases):
    if case["q_len"] * case["batch"] > 6000:
        _MOCK.clear(); torch.cuda.empty_cache()
    data = H.make_case(case, weights, seed=500 + ci)
    plan = M._plan_for(data, state)
    torch.empty, torch.empty_like = p_empty, p_empty_like
    try:
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            M.kernel_fn(data, state)
        torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = M.kernel_fn(data, state)
    finally:

        torch.empty, torch.empty_like = _empty, _empty_like
    bad = 0; worst = ""
    t0 = time.time()
    for r in range(N):
        fresh = H.make_case(case, weights, seed=20000 + 1000 * ci + r)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor):
                data[k].copy_(v)
        g.replay(); torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, gout), weights)
        if not ok:
            bad += 1; worst = msg[:150]
        del fresh
    print(f"case {case} moe {plan['moe'][0]}: {N} poisoned replays, bad {bad} {worst} ({time.time()-t0:.0f}s)", flush=True)
    del g, gout, data
    torch.cuda.empty_cache()
print("DONE")
