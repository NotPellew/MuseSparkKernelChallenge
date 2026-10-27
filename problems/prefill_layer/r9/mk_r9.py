"""Round 9: build a prefill candidate from cand_r8_f2.py (check 773bf78c 1.424x).
Adds the "ck" cold-expert kernel pair (r9/ck_block.py): TUNED[("ck", bucket)] = (K1 variant, K2 variant) routes the
hybrid's cold experts (0 < cnt <= thr) through ck instead of the MoE track's fx K1/K2 (T <= thr / fu_max_t branches
unchanged). ck needs the fx repack (fx_ok); if its build, self-test or validation fails, the bucket keeps the fx
cold path (= cand_r8_f2's path).
usage: python mk_r9.py OUT.py [--tuned "<dict literal merged into TUNED>"] [--lab LABFILE] [--doc TEXT]"""
import argparse
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tuned", default="{}")
ap.add_argument("--lab", default="")
ap.add_argument("--doc", default="")
ap.add_argument("--base", default=os.path.join(PF, "cand_r8_f2.py"))
ap.add_argument("--ckv", default="", help="python list literal replacing CK_VARIANTS")
ap.add_argument("--ckblock", default=os.path.join(HERE, "ck_block.py"))
args = ap.parse_args()

src = open(args.base).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


ck = open(args.ckblock).read()
if args.ckv:
    i = ck.index("CK_VARIANTS = [")
    j = ck.index("]\n", i)
    ck = ck[:i] + "CK_VARIANTS = " + repr(ast.literal_eval(args.ckv)) + ck[j + 1:]

rep('''def _moe_hybrid_fx(x, topk_w, lid, state, choice):''', ck + '''

def _ck_choice(state, T):
    """(K1 variant, K2 variant) of the ck cold path for this call's bucket, or None (fx cold path)."""
    if not state.get("ck_ok"):
        return None
    f = state.get("ck_force", "none")
    if f != "none":
        return f
    return state["tuned"].get(("ck", _t_bucket(T)))


def _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv):
    """_moe_hybrid_fx with the cold experts through the ck pair (no compaction: ck has no token limit). ckv = (K1
    variant, K2 variant[, thr]): thr overrides the hot threshold; thr >= T (shape-only: no expert can have more
    routes than tokens) -> every local route through ck, no dequant / quack."""
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    thr = ckv[2] if len(ckv) > 2 else choice[1]
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if thr >= T:
        yc, posc = _ck_y(x, lid, state, thr, ckv[0], ckv[1])
        _wsum_hc_kernel[(T,)](yc, yc, topk_w, lid, posc, posc, state["gs2"], state["post_expert_w"], out,
                              POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, HOT=False, num_warps=_kwarps(state, T, "wsum", 8))
        return out
    lidc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    lidh = torch.empty(n_routes, dtype=torch.int32, device=dev)
    cnth = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    _hsplit_kernel[(triton.cdiv(n_routes, 1024),)](lid, state["cnt"], lidc, lidh, n_routes, thr, BLOCK=1024,
                                                   num_warps=4)
    _hcnt_kernel[(1,)](state["cnt"], cnth, thr, E=N_LOCAL, num_warps=1)
    ov = choice[6] if len(choice) > 6 else 0
    if ov:  # cold experts' ck pair on a second stream beside the hot dequant + quack path
        main = torch.cuda.current_stream()
        ss = state["fx_stream"]
        ss.wait_stream(main)
        with torch.cuda.stream(ss):
            yc, posc = _ck_y(x, lidc, state, thr, ckv[0], ckv[1], nsm=ov)
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        main.wait_stream(ss)
        if not torch.cuda.is_current_stream_capturing():
            yc.record_stream(main)
            posc.record_stream(main)
            x.record_stream(ss)
            lidc.record_stream(ss)
    else:
        yq, posmap = _quack_y(x, lidh, cnth, state, ("qk",) + tuple(choice[2:4]))
        yc, posc = _ck_y(x, lidc, state, thr, ckv[0], ckv[1])
    _wsum_hc_kernel[(T,)](yq, yc, topk_w, lid, posmap, posc, state["gs2"], state["post_expert_w"], out, POST_NORM_EPS,
                          H=D_EXPERT, TOPK_=TOPK, HOT=True, num_warps=_kwarps(state, T, "wsum", 8))
    return out


def _ck_prepare(state):
    """Build the ck pair and self-test it against the fx cold path (same hybrid, same routing) at T=1100 / 3000."""
    _ck_build()
    dev = state["fx_zrow"].device
    gen = torch.Generator(device=dev).manual_seed(29)
    state["ck_ok"] = True
    worst = 0.0
    for T, counts in ((1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2)),
                      (3000, (1819, 922, 762, 128, 127, 100, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1))):
        lid, w, cnt = _lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:N_LOCAL].copy_(cnt)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for vi in sorted({v for k, v in state["tuned"].items() if k[0] == "ck"} | set(CK_SELFTEST)):
            if _CK["occ"][vi[0]] <= 0 or _CK["occ"][vi[1]] <= 0:
                raise RuntimeError(f"ck variant {vi} does not fit")
            out = _moe_hybrid_ck(x, w, lid, state, ("hf", 128, (128, 256, 2, 0), (128, 256, 1, 0), "b256"), vi)
            torch.cuda.synchronize()
            err = _rel(out, ref)
            worst = max(worst, err)
            if not (err < 2e-2) or not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"ck self-test T={T} {vi}: rel err {err:.3e}")
        del x, ref, lid, w
    state["cnt"].zero_()
    print(f"[ck] self-test ok, worst rel err {worst:.2e}", flush=True)


def _moe_hybrid_fx(x, topk_w, lid, state, choice):''')

rep('''    if T <= choice[1] or (len(choice) > 5 and T <= choice[5]):
        # no expert can be hot (at most one route per token and expert), or few tokens (H200: T=300 all-fused 257 us
        # vs hybrid 422): every route through the fused kernels with the MoE track's per-bs config
        return _fx_run(x, lid.view(T, TOPK), topk_w, state, "auto")
''', '''    if T <= choice[1] or (len(choice) > 5 and T <= choice[5]):
        # no expert can be hot (at most one route per token and expert), or few tokens (H200: T=300 all-fused 257 us
        # vs hybrid 422): every route through the fused kernels with the MoE track's per-bs config
        return _fx_run(x, lid.view(T, TOPK), topk_w, state, "auto")
    ckv = _ck_choice(state, T)
    if ckv is not None:
        return _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv)
''')

# prepare: build + self-test ck after the fx prepare
rep('''        print(f"[fx] prepare {time.time() - t_fx:.1f}s ok={state['fx_ok']}", flush=True)
        torch.cuda.empty_cache()
''', '''        print(f"[fx] prepare {time.time() - t_fx:.1f}s ok={state['fx_ok']}", flush=True)
        torch.cuda.empty_cache()
    state["ck_ok"] = False
    if state.get("fx_ok") and state["fx_sf_fast"] and (LAB or any(k[0] == "ck" for k in state["tuned"])):
        t_ck = time.time()
        try:
            _ck_prepare(state)
        except Exception as e:  # noqa: BLE001
            state["ck_ok"] = False
            msg = str(e)
            i = msg.find("error")
            print(f"[ck] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 800]}", flush=True)
        print(f"[ck] prepare {time.time() - t_ck:.1f}s ok={state['ck_ok']}", flush=True)
        torch.cuda.empty_cache()
''')

# validation: a bucket with ck validates with ck first; on failure the ck entry is dropped (fx cold path = r8_f2)
rep('''        if _validate_one(state, key, choice, dev, gen):
            continue
        fb = FALLBACK.get(key)''', '''        if _validate_one(state, key, choice, dev, gen):
            continue
        if _ck_choice(state, key[1]) is not None:
            state["tuned"].pop(("ck", key[1]), None)
            print(f"[validate] moe T{key[1]}: ck dropped, fx cold path", flush=True)
            if _validate_one(state, key, choice, dev, gen):
                continue
        fb = FALLBACK.get(key)''')

src = src.replace("CK_SMEM_LOCAL = None", "CK_SMEM_LOCAL = None")
rep("CK_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)",
    "CK_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)\n"
    "CK_SELFTEST = []  # extra (K1, K2) variant pairs the prepare self-test runs (LAB)")

tuned = ast.literal_eval(args.tuned)
if tuned:
    i = src.index("TUNED: dict = ")
    j = src.index("\n", i)
    cur = ast.literal_eval(src[i + len("TUNED: dict = "):j])
    cur.update(tuned)
    src = src[:i] + "TUNED: dict = " + repr(cur) + src[j:]

if args.lab:
    lab = open(args.lab).read()
    rep('''LAB = False


def prepare(weights):''', lab + '''


def prepare(weights):''')
if args.doc:
    rep('"""', '"""' + args.doc + "\n", 1) if src.startswith('"""') else None
open(args.out, "w").write(src)
print("wrote", args.out, len(src))
