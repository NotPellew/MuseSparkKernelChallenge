"""ckw pair (setup + scatter + K1 + K2 via the file's own _ckw_y) on the judge weights, crafted routings, NaN-poisoned
buffers; every selected route's y row vs an FP32 oracle on reference.dequantize; posc mask / uniqueness.
usage: san_ckw_h200.py CANDIDATE.py (copied from the r10_f4 Opus review driver /tmp/presub_r10f4/san_ckw.py for the 2026-10-27 rental; runs the REAL sm_90a ckw path)   env SETS=A,B,..  (sm_120: CKW_HOPPER=0 -> mma.sync over the same smem ring)"""
import importlib.util, os, sys, torch
import torch.nn.functional as F
REPO = os.environ.get('OKC_REPO', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, 'problems/prefill_layer'))
import reference
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
# H200: real shared-memory limits (no local 99 KB override), so the shipped S=8 / 169 KB ckw variants run
dev = "cuda"
W = reference.generate_weights(reference.WEIGHTS_SEED)
state = {"fx_w13_gs": (W["w13_gs"].float() * 256.0).contiguous(), "fx_w2_gs": (W["w2_gs"].float() * 256.0).contiguous()}
kw = M._ckw_repack(W, 0, M.N_LOCAL)
for k in ("w13_q", "w13_s", "w2_q", "w2_s", "w13_nrb", "w2_nrb"):
    state["kw_" + k] = kw[k]
del kw; torch.cuda.empty_cache()
state["cnt"] = torch.zeros(2 * M.N_LOCAL, dtype=torch.int32, device=dev)
ext = M._ck_build()
print("ckw variants", M.CKW_VARIANTS, "occ", M._CKW["occ"], flush=True)
assert M._CKW["occ"][0] > 0 and M._CKW["occ"][1] > 0
BIG = 1 << 20
SETS = {
    "A": (300, (150, 80, 40, 20, 9, 3, 1), BIG),          # classes 128/64/32/16, 2-chunk expert (128 + 22)
    "B": (300, (150, 80, 40, 20, 9, 3, 1), 128),          # hybrid: 150 hot excluded
    "C": (64, (), BIG),                                    # zero local routes: na = 0
    "D": (257, (257,), BIG),                               # one expert with every token: chunks 128, 128, 1
    "E": (600, (257, 256, 255, 129, 128, 127, 65, 64, 33, 32, 17, 16, 2, 1), 256),  # 3012-bucket thr edges
    "F": (64, (8,) * 32, BIG),                             # all 32 experts, equal counts
    "G": (40, (30, 12, 5, 1), BIG),
    "H": (1506, (1506, 900, 700, 300, 129, 1), BIG),       # 753-bucket top edge: 12-chunk expert
}
sel = os.environ.get("SETS", ",".join(SETS)).split(",")
_empty = torch.empty
def p_empty(*a, **k):
    t = _empty(*a, **k)
    if t.dtype.is_floating_point: t.fill_(float("nan"))
    elif t.dtype in (torch.int32, torch.int64): t.fill_(-123456)
    return t
gen = torch.Generator(device=dev).manual_seed(5)
bad = 0
for name in sel:
    T, counts, thr = SETS[name]
    lid, w, cnt = M._lab_routing(T, counts, gen, dev)
    state["cnt"].zero_(); state["cnt"][:M.N_LOCAL].copy_(cnt)
    x = (torch.randn((T, M.D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    n_routes = T * M.TOPK
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev); lidh = torch.empty_like(lidc)
    M._hsplit_kernel[(M.triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, thr, BLOCK=1024, num_warps=4)
    src = lid if thr >= T else lidc               # as _moe_hybrid_ck: thr >= T passes lid itself
    torch.cuda.synchronize()
    torch.empty = p_empty
    try:
        y, posc = M._ckw_y(x, src, state, thr, 0, 1)
        torch.cuda.synchronize()
    finally:
        torch.empty = _empty
    lv = lid.view(T, M.TOPK).long()
    cntc = cnt.long().cpu()
    selm = torch.zeros(n_routes, dtype=torch.bool, device=dev)
    yref = torch.zeros((n_routes, M.D_EXPERT), dtype=torch.float32, device=dev)
    for e in range(M.N_LOCAL):
        c = int(cntc[e])
        if c == 0 or c > thr: continue
        tok, slot = (lv == e).nonzero(as_tuple=True)
        w13 = reference.dequantize(W["w13"][e], W["w13_sf"][e], W["w13_gs"][e]).float()
        h = x[tok].float() @ w13.T; del w13
        inter = (F.silu(h[:, :M.D_EXPERT]) * h[:, M.D_EXPERT:]).to(torch.bfloat16).float()
        w2 = reference.dequantize(W["w2"][e], W["w2_sf"][e], W["w2_gs"][e]).float()
        r = tok * M.TOPK + slot
        yref[r] = inter @ w2.T; del w2
        selm[r] = True
    pc = posc.long()
    P = y.shape[0]
    ok_mask = bool(((pc >= 0) == selm).all())
    used = pc[selm]
    ok_uniq = used.numel() == 0 or (int(used.min()) >= 0 and int(used.max()) < P and used.unique().numel() == used.numel())
    rows = selm.nonzero().squeeze(1)
    if rows.numel():
        got = y[pc[rows]]
        ref = yref[rows]
        err = float((got - ref).norm() / ref.norm().clamp(min=1e-30))
        wr = float(((got - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)).max())
        fin = bool(torch.isfinite(got).all())
    else:
        err = wr = 0.0; fin = True
    ok = ok_mask and ok_uniq and fin and err < 5e-3 and wr < 2e-2
    bad += not ok
    print(f"set {name} T={T} thr={thr} routes {int(selm.sum())} experts {int(((cntc > 0) & (cntc <= thr)).sum())}: "
          f"err {err:.2e} worst row {wr:.2e} finite {fin} posc mask {ok_mask} unique {ok_uniq} -> {'ok' if ok else 'BAD'}", flush=True)
    del y, posc, yref, x
    torch.cuda.empty_cache()
print("ALL OK" if bad == 0 else f"BAD {bad}")
