"""Local unit test of the ckw pair (sm_120 emulation path): correctness vs a torch reference on judge-like lists
(cold experts thr 128, and every expert thr big), every usable ckw variant pair. usage: t_ckw.py CAND.py [--time]"""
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
M.CKW_SMEM_LOCAL = 99 * 1024
dev = "cuda"
NE = int(os.environ.get("NE", "32"))
weights = reference.generate_weights(reference.WEIGHTS_SEED)
state = {}
rp = M._fx_repack(weights, 0, M.N_LOCAL)
for k in ("w13_gs", "w2_gs"):
    state["fx_" + k] = rp[k]
print("sf_fast", rp["sf_fast"])
del rp
KIND = os.environ.get("KIND", "w")
kw = M._ckw_repack(weights, 0, M.N_LOCAL)
for k in ("w13_nrb", "w2_nrb"):
    state["kw_" + k] = kw[k]
for nm in ("w13", "w2"):
    if KIND == "w2":
        qb, sb = zip(*[M._ckw2_layout(kw[nm + "_q"][e], kw[nm + "_s"][e]) for e in range(M.N_LOCAL)])
        state["kw2_" + nm + "_q"] = torch.stack(qb).contiguous()
        state["kw2_" + nm + "_s"] = torch.stack(sb).contiguous()
        del qb, sb
    else:
        state["kw_" + nm + "_q"] = kw[nm + "_q"]
        state["kw_" + nm + "_s"] = kw[nm + "_s"]
del kw
state["kw2_err"] = torch.zeros(4, dtype=torch.int32, device=dev)
torch.cuda.empty_cache()
state["w13r"], state["w2r"] = weights["w13"], weights["w2"]
state["w13s"], state["w2s"] = weights["w13_sf"], weights["w2_sf"]
state["gs13"] = (weights["w13_gs"].float() * M.GS_SHIFT).contiguous()
state["gs2"] = (weights["w2_gs"].float() * M.GS_SHIFT).contiguous()
state["cnt"] = torch.zeros(2 * M.N_LOCAL, dtype=torch.int32, device=dev)
ext = M._ck_build()
VAR = M.CKW2_VARIANTS if KIND == "w2" else M.CKW_VARIANTS
OCC = M._CKW["occ2"] if KIND == "w2" else M._CKW["occ"]
YF = M._ckw2_y if KIND == "w2" else M._ckw_y
nv = len(VAR)
ok_v = [i for i in range(nv) if OCC[i] > 0]
print("usable", KIND, "variants", ok_v, [VAR[i] for i in ok_v])

CASES = {
    753: ((666, 381, 143, 127, 40, 25, 20, 11, 5, 4, 2, 1),),
    300: ((150, 80, 40, 20, 9, 3, 1),),
    40: ((30, 12, 5, 1),),
}
if os.environ.get("ONLY_T"):
    CASES = {int(t): CASES[int(t)] for t in os.environ["ONLY_T"].split(",")}
if os.environ.get("BIG"):
    CASES[3012] = ((2165, 1225, 720, 426, 410, 204, 152, 98, 80, 77, 48, 45, 42, 35, 9, 2),)
dec = {}


def wdec(name, e):
    k = (name, e)
    if k not in dec:
        dec[k] = M._torch_decode(state[name + "r"][e], state[name + "s"][e])
    return dec[k]


def ref_rows(x, lid, cnt, thr):
    T = x.shape[0]
    lidv = lid.view(T, M.TOPK).long()
    y = torch.zeros((T * M.TOPK, M.D_EXPERT), dtype=torch.float32, device=dev)
    sel = torch.zeros(T * M.TOPK, dtype=torch.bool, device=dev)
    for e in range(M.N_LOCAL):
        c = int(cnt[e])
        if c == 0 or c > thr:
            continue
        tok, slot = (lidv == e).nonzero(as_tuple=True)
        h = (x[tok] @ wdec("w13", e).T).float() * state["gs13"][e]
        inter = (F.silu(h[:, :M.D_EXPERT]) * h[:, M.D_EXPERT:]).to(torch.bfloat16)
        yy = (inter @ wdec("w2", e).T).float() * state["gs2"][e]
        r = tok * M.TOPK + slot
        y[r] = yy
        sel[r] = True
    return y, sel


gen = torch.Generator(device=dev).manual_seed(5)
bad = 0
pairs = [(i, i + 1) for i in range(0, nv, 2) if i in ok_v and i + 1 in ok_v]
for T, lists in CASES.items():
    for li, counts in enumerate(lists):
        lid, w, cnt = M._lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:M.N_LOCAL].copy_(cnt)
        x = (torch.randn((T, M.D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        for thr in (128, 1 << 20):
            n_routes = T * M.TOPK
            lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
            lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
            M._hsplit_kernel[(M.triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, thr,
                                                               BLOCK=1024, num_warps=4)
            yref, sel = ref_rows(x, lid, cnt, thr)
            rows = sel.nonzero().squeeze(1)
            for v1, v2 in pairs:
                y, posc = YF(x, lidc, state, thr, v1, v2)
                torch.cuda.synchronize()
                pc = posc.long()
                assert bool(((pc >= 0) == sel).all()), "posc mask mismatch"
                got = y[pc[rows]]
                err = float((got - yref[rows]).norm() / yref[rows].norm().clamp(min=1e-30))
                worst_row = float(((got - yref[rows]).norm(dim=1) / yref[rows].norm(dim=1).clamp(min=1e-30)).max())
                fin = bool(torch.isfinite(got).all())
                perr = int(state["kw2_err"].max())
                st = "ok" if err < 5e-3 and worst_row < 2e-2 and fin and perr == 0 else f"BAD perr={perr}"
                state["kw2_err"].zero_()
                bad += st != "ok"
                msg = (f"T={T}#{li} thr {thr} routes {int(sel.sum())} v{v1},{v2} {VAR[v1]} err {err:.2e} "
                       f"row {worst_row:.2e} {st}")
                if "--time" in sys.argv:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for _ in range(5):
                            YF(x, lidc, state, thr, v1, v2)
                    g.replay()
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(4):
                        g.replay()
                    torch.cuda.synchronize()
                    msg += f" {(time.time() - t0) / 20 * 1e6:.0f} us"
                print(msg, flush=True)
print("BAD" if bad else "ALL OK", bad)
