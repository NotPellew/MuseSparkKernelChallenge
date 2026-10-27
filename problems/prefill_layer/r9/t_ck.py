"""Local unit test of the ck cold-expert pair (sm_120): correctness vs a torch reference on judge-like cold lists,
plus timing vs the fx K1/K2 pair (local GPU, indicative only). usage: t_ck.py CAND.py [--fx] [--time]"""
import importlib.util
import os
import sys
import time

HERE = '/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer'
sys.path.insert(0, HERE)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.CK_SMEM_LOCAL = 99 * 1024
dev = "cuda"
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {}
rp = M._fx_repack(weights, 0, M.N_LOCAL)
for k in ("w13_q", "w13_s", "w13_gs", "w2_q", "w2_s", "w2_gs", "w13_nrb", "w2_nrb"):
    state["fx_" + k] = rp[k]
print("sf_fast", rp["sf_fast"])
state["fx_zrow"] = torch.zeros(M.FX_HD, dtype=torch.bfloat16, device=dev)
state["w13r"], state["w2r"] = weights["w13"], weights["w2"]
state["w13s"], state["w2s"] = weights["w13_sf"], weights["w2_sf"]
state["gs13"] = (weights["w13_gs"].float() * M.GS_SHIFT).contiguous()
state["gs2"] = (weights["w2_gs"].float() * M.GS_SHIFT).contiguous()
state["cnt"] = torch.zeros(2 * M.N_LOCAL, dtype=torch.int32, device=dev)
state["post_expert_w"] = weights["post_expert_norm"].to(torch.bfloat16)
ext = M._ck_build()
nv = len(M.CK_VARIANTS)
ok_v = [i for i in range(nv) if M._CK["occ"][i] > 0]
print("usable variants", ok_v)

CASES = {
    753: ((666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1),
          (572, 215, 176, 104, 94, 60, 57, 45, 25, 24, 12, 12, 4, 4, 2, 2, 1, 1)),
    3012: ((2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2),),
    300: ((150, 80, 40, 20, 9, 3, 1),),
    40: ((30, 12, 5, 1),),
}
THR = int(os.environ.get("THR", "128"))
dec = {}


def wdec(name, e):
    k = (name, e)
    if k not in dec:
        dec[k] = M._torch_decode(state[name + "r"][e], state[name + "s"][e])
    return dec[k]


def ref_cold(x, lid, cnt):
    """per route rows y [T*8, H] fp32 (gs2 applied) for the cold routes; mask of cold routes"""
    T = x.shape[0]
    lidv = lid.view(T, M.TOPK).long()
    y = torch.zeros((T * M.TOPK, M.D_EXPERT), dtype=torch.float32, device=dev)
    cold = torch.zeros(T * M.TOPK, dtype=torch.bool, device=dev)
    for e in range(M.N_LOCAL):
        c = int(cnt[e])
        if c == 0 or c > THR:
            continue
        tok, slot = (lidv == e).nonzero(as_tuple=True)
        h = (x[tok] @ wdec("w13", e).T).float() * state["gs13"][e]
        inter = (F.silu(h[:, :M.D_EXPERT]) * h[:, M.D_EXPERT:]).to(torch.bfloat16)
        yy = (inter @ wdec("w2", e).T).float() * state["gs2"][e]
        r = tok * M.TOPK + slot
        y[r] = yy
        cold[r] = True
    return y, cold


gen = torch.Generator(device=dev).manual_seed(5)
bad = 0
for T, lists in CASES.items():
    for li, counts in enumerate(lists):
        lid, w, cnt = M._lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:M.N_LOCAL].copy_(cnt)
        n_routes = T * M.TOPK
        lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
        lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
        M._hsplit_kernel[(M.triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, THR, BLOCK=1024,
                                                           num_warps=4)
        x = (torch.randn((T, M.D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        yref, cold = ref_cold(x, lid, cnt)
        rows = cold.nonzero().squeeze(1)
        for vi in range(0, nv, 2):
            if vi not in ok_v or vi + 1 not in ok_v:
                continue
            y, posc = M._ck_y(x, lidc, state, THR, vi, vi + 1)
            torch.cuda.synchronize()
            pc = posc.long()
            assert bool(((pc >= 0) == cold).all()), "posc mask mismatch"
            got = y[pc[rows]]
            err = float((got - yref[rows]).norm() / yref[rows].norm().clamp(min=1e-30))
            fin = bool(torch.isfinite(got).all())
            st = "ok" if err < 5e-3 and fin else "BAD"
            bad += st != "ok"
            msg = f"T={T}#{li} cold {int(cold.sum())} v{vi},{vi + 1} {M.CK_VARIANTS[vi]} err {err:.2e} {st}"
            if "--time" in sys.argv:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(5):
                        M._ck_y(x, lidc, state, THR, vi, vi + 1)
                g.replay()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(10):
                    g.replay()
                torch.cuda.synchronize()
                msg += f" {(time.time() - t0) / 50 * 1e6:.0f} us"
            print(msg, flush=True)
print("BAD" if bad else "ALL OK", bad)
