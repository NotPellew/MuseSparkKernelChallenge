"""Local sm_120 gate for the r11 Fh splice. Emulation path only (WSK_LOCAL_S=3, WSK_LOCAL_KPS=1).
Does not call prepare() (that needs quack / sglang). Usage: t_fh.py CAND.py
"""
import importlib.util
import sys

import torch

HERE = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer"
sys.path.insert(0, HERE)
import reference  # noqa: E402

spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.WSK_LOCAL_S = 3
M.WSK_LOCAL_KPS = 1
dev = "cuda"
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {
    "w13r": weights["w13"],
    "w2r": weights["w2"],
    "w13s": weights["w13_sf"],
    "w2s": weights["w2_sf"],
    "gs13": (weights["w13_gs"].float() * M.GS_SHIFT).contiguous(),
    "gs2": (weights["w2_gs"].float() * M.GS_SHIFT).contiguous(),
    "post_expert_w": torch.randn(M.D_EXPERT, device=dev, dtype=torch.bfloat16) * 0.01,
    "cnt": torch.zeros(2 * M.N_LOCAL, dtype=torch.int32, device=dev),
}
M._fh_arm(state)
print("armed", flush=True)

bad = 0
gen = torch.Generator(device=dev).manual_seed(5)


def check(tag, T, counts, thr):
    global bad
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    state["cnt"].zero_()
    state["cnt"][:M.N_LOCAL].copy_(cnt)
    x = (torch.randn((T, M.D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    ref = M._moe_reference(x, w, lid, state)
    bufs = M._fh_alloc(T, dev)
    out = M._fh_all(x, w, lid, state, bufs)
    torch.cuda.synchronize()
    err = M._rel(out, ref)
    out2 = M._fh_all(x, w, lid, state, bufs)
    torch.cuda.synchronize()
    err2 = M._rel(out2, ref)
    # Hot ids only, cold rows filled in pair order by the torch reference of those experts, then the same wsum.
    n = T * M.TOPK
    lidc = torch.empty(n, dtype=torch.int32, device=dev)
    lidh = torch.empty(n, dtype=torch.int32, device=dev)
    M._hsplit_kernel[(M.triton.cdiv(n, 1024),)](lid, state["cnt"], lidc, lidh, n, thr, BLOCK=1024, num_warps=4)
    bufs["rdy"].zero_()
    M._fh_launch(x, lidh, state, bufs)
    yc = torch.zeros((n, M.D_EXPERT), dtype=torch.float32, device=dev)
    posc = torch.full((n,), -1, dtype=torch.int32, device=dev)
    lidv = lid.view(T, M.TOPK)
    # Cold routes: pair row = route index, gs already applied, matching what ck would hand the wsum.
    for e in range(M.N_LOCAL):
        if int(cnt[e]) == 0 or int(cnt[e]) > thr:
            continue
        tok, slot = (lidv == e).nonzero(as_tuple=True)
        w13 = M._torch_decode(state["w13r"][e], state["w13s"][e])
        h = (x[tok] @ w13.T).float() * state["gs13"][e]
        inter = (torch.nn.functional.silu(h[:, :M.D_EXPERT]) * h[:, M.D_EXPERT:]).to(torch.bfloat16)
        w2 = M._torch_decode(state["w2r"][e], state["w2s"][e])
        yy = (inter @ w2.T).float() * state["gs2"][e]
        r = tok * M.TOPK + slot
        yc[r] = yy
        posc[r] = r.to(torch.int32)
    M._fh_wsum(T, bufs["y"], yc, w, lid, posc, state, bufs["out"])
    bufs["rdy"].zero_()
    torch.cuda.synchronize()
    errm = M._rel(bufs["out"], ref)
    fin = bool(torch.isfinite(out).all() and torch.isfinite(out2).all() and torch.isfinite(bufs["out"]).all())
    st = "ok" if err < 2e-2 and err2 < 2e-2 and errm < 2e-2 and fin else "BAD"
    bad += st != "ok"
    print(f"{tag} T={T} thr {thr} all {err:.3e} replay {err2:.3e} mix {errm:.3e} {st}", flush=True)
    del x, ref, bufs


check("small", 40, (30, 12, 5, 1), 8)
check("mid", 300, (150, 80, 40, 20, 9, 3, 1), 32)
print("BAD" if bad else "ALL OK", bad, flush=True)
raise SystemExit(bad)
