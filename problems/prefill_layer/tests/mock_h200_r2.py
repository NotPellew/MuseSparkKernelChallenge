"""Run a sweep candidate's full TUNE path locally with the H200-only pieces mocked, so every selection /
formatting branch executes: FA3 (graph-capturable torch stand-in, paged and contiguous), Marlin (our own
MoE under the marlin name), torch._grouped_mm (capturable stand-in). Small buckets keep it quick.
Then checks the tuned plan against reference.check_implementation on a few cases.

usage: flock /tmp/okc_gpu.lock .venv-judge/bin/python problems/prefill_layer/tests/mock_h200.py <cand.py>
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import reference  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cand_sweep2.py")
spec = importlib.util.spec_from_file_location("cand", path)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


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
        att = torch.einsum("lkgd,skd->lkgs", qq, keys) * softmax_scale
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out[b * L:(b + 1) * L] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(L, hq, d).to(torch.bfloat16)
    return out


def fake_grouped_mm(a, b, offs=None, bias=None, out_dtype=None):
    """Capturable stand-in: every group's product over all rows, kept where the row is in the group."""
    starts = torch.cat((torch.zeros(1, dtype=offs.dtype, device=offs.device), offs[:-1]))
    r = torch.arange(a.shape[0], device=a.device)
    out = torch.zeros((a.shape[0], b.shape[2]), dtype=torch.float32, device=a.device)
    for g in range(b.shape[0]):
        m = ((r >= starts[g]) & (r < offs[g])).float()[:, None]
        out += m * (a @ b[g]).float()
    return out.to(torch.bfloat16)


M._fa3 = fake_fa3
M._HAVE["fa3"] = True
M._HAVE["marlin"] = True
M._marlin_bank = lambda weights: {"mock": True}
_MARLIN_STANDIN = ("tri", (32, 128, 64, 1, 4, 2, 1), (32, 128, 64, 1, 4, 2, 1), 0, 0)
def _marlin_standin(x, w, lid, state, bsm=None):
    """Stand-in for SGLang Marlin: our tri path with its own counts (Marlin does not use our histogram)."""
    c = state["cnt"]
    c.zero_()
    c[:M.N_LOCAL].scatter_add_(0, lid.clamp(min=0).long(), (lid >= 0).int())
    cfg = (32, 128, 64, 1, 4, 2, 1) if bsm is None else (bsm, 128, 64, 1, 4, 2, 1)
    return M._moe_ours(x, w, lid, state, ("tri", cfg, cfg, 0, 0))


M._moe_marlin = _marlin_standin
torch._grouped_mm = fake_grouped_mm
# small buckets / cases so the whole sweep runs in a few minutes on a 16 GB card; cap stages to fit 101 KB smem
M.T_BUCKETS = (96, 384, 1536)
M.SMALL_T = 96
M.DEQ_MIN_T = 96
M.CTX_BUCKETS = (1024, 2048, 3000)
M.ATTN_CASES = ((1, 3000, "sliding", 96), (1, 3000, "full", 96), (4, 3000, "sliding", 96), (4, 3000, "full", 96),
                (1, 0, "full", 1536), (1, 1024, "sliding", 1536), (1, 1024, "full", 1536), (1, 2048, "full", 1536))
for name in ("_gemm1_cfgs", "_gemm2_cfgs", "_deq_cfgs"):
    f = getattr(M, name)
    setattr(M, name, (lambda f: lambda *a: [c[:5] + (min(c[5], 2),) + c[6:] for c in f(*a)][:6])(f))
M.TUNE = True
M.TUNE_REPS = 3
t0 = time.time()
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = M.prepare({k: v.clone() for k, v in weights.items()})
print(f"prepare {time.time() - t0:.0f}s")
fails = 0
for i, case in enumerate([dict(batch=1, ctx=3000, layer="full", q_len=96, page=1),
                          dict(batch=4, ctx=3000, layer="full", q_len=96, page=1),
                          dict(batch=1, ctx=1024, layer="full", q_len=1536, page=1),
                          dict(batch=3, ctx=500, layer="full", q_len=200, page=64, dist="outliers"),
                          dict(batch=1, ctx=2048, layer="sliding", q_len=1536, page=1, kv_scale=1 / 64)]):
    c = {**case, "seed": 77 + i}
    c["local_start"] = reference.case_fields(c, weights)["local_start"]
    data = reference.generate_input(**c)
    plan = M._plan_for(data, state)
    out = M.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
    fails += not ok
    print("PASS" if ok else "FAIL", case, plan["moe"][0], plan["attn"], "\n    ", msg[:150], flush=True)
print("ALL OK" if not fails else f"{fails} FAILED")
# forced ("marlin", bsm) plan through _layer and the replay check (H200-only branch)
for tb in M.T_BUCKETS:
    state["tuned"][("moe", tb)] = ("marlin", 32)
print("marlin32 replay", M._moe_replay_check(state, ("marlin", 32), 384, "cuda", torch.Generator(device="cuda").manual_seed(1)))
c = dict(batch=1, ctx=1024, layer="full", q_len=1536, page=1, seed=91)
c["local_start"] = reference.case_fields(c, weights)["local_start"]
data = reference.generate_input(**c)
out = M.kernel_fn(data, state)
ok, msg = reference.check_implementation(data, reference.collect(data, out), weights)
print("marlin32 layer", "PASS" if ok else "FAIL", msg[:100])
