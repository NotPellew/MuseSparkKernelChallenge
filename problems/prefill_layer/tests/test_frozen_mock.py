"""A frozen candidate with the H200-only pieces mocked (FA3 stand-in, Marlin stand-in = our tri path with its own
counts): its TUNED table (deq configs shrunk to fit 101 KB smem when SHRINK=1), prepare's _validate_frozen, then
eager + fresh-input replays through reference.check_implementation, incl. a T=8192 case (-> the 16384 bucket)."""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, reference, dev_harness as H
spec = importlib.util.spec_from_file_location("cand", os.path.join(HERE, sys.argv[1]))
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
print("TUNED", {k: v for k, v in M.TUNED.items() if k[0] == "moe"})
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
cases = [H.TESTS[0], H.TESTS[4], dict(batch=1, ctx=0, layer="full", q_len=8192, page=1, dist="soft"),
         dict(batch=1, ctx=3000, layer="full", q_len=8192, page=1, dist="soft")]
ok_all = True
for i, case in enumerate(cases):
    data = H.make_case(case, weights, seed=1000 + i)
    plan = M._plan_for(data, state)
    out = M.kernel_fn(data, state); torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        M.kernel_fn(data, state)
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = M.kernel_fn(data, state)
    fresh = H.make_case(case, weights, seed=9000 + i)
    for k, v in fresh.items():
        if isinstance(v, torch.Tensor):
            data[k].copy_(v)
    g.replay(); torch.cuda.synchronize()
    ok2, msg2 = reference.check_implementation(data, reference.collect(data, gout), weights)
    ok_all &= ok and ok2
    print("PASS" if ok else "FAIL", "replay", "PASS" if ok2 else "FAIL", case, plan["moe"][0], plan["attn"], msg[:70], flush=True)
    del g, gout, data, fresh, out
    torch.cuda.empty_cache()
print("ALL OK" if ok_all else "SOME FAILED")
