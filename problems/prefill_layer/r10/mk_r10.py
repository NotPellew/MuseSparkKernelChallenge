"""Round 10: build a prefill candidate from r9/cand_r9_f2.py (check 921000ff 1.410x).
Adds "ckw" (r10/ckw_block.py): the ck task structure with Hopper RS-wgmma, compiled into the ck module (one build,
sm_90a). TUNED[("ck", bucket)] = ("w", K1 ckw variant, K2 ckw variant[, thr]) routes the hybrid's cold experts (or
every expert when thr >= T) through ckw. If the ckw build / self-test fails, ckw_ok stays False and every "w" choice
falls back to the bucket's ck / fx path (= cand_r9_f2's path).
usage: python mk_r10.py OUT.py [--tuned "<dict literal merged into TUNED>"] [--lab LABFILE] [--ckwv "<list>"]"""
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
ap.add_argument("--base", default=os.path.join(PF, "r9", "cand_r9_f2.py"))
ap.add_argument("--ckwv", default="", help="python list literal replacing CKW_VARIANTS")
ap.add_argument("--ckw_selftest", default="", help="python list literal of (K1, K2) ckw pairs to self-test")
ap.add_argument("--ckw2v", default="", help="python list literal replacing CKW2_VARIANTS")
ap.add_argument("--ckw2_selftest", default="", help="python list literal of (K1, K2) ckw2 pairs to self-test")
args = ap.parse_args()

src = open(args.base).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


blk = open(os.path.join(HERE, "ckw_block.py")).read()
if args.ckwv:
    i = blk.index("CKW_VARIANTS = [")
    j = blk.index("]\n", i)
    blk = blk[:i] + "CKW_VARIANTS = " + repr(ast.literal_eval(args.ckwv)) + blk[j + 1:]
if args.ckw2v.replace(" ", "") == "[]":  # frozen files without ckw2: drop its source block entirely
    i = blk.index("\n\n# ------------------------------------------------------------------ ckw2:")
    blk = blk[:i] + "\n\nCKW2_VARIANTS = []  # (ckw2 not built in this file)\n"
elif args.ckw2v:
    i = blk.index("CKW2_VARIANTS = [")
    j = blk.index("]\n", i)
    blk = blk[:i] + "CKW2_VARIANTS = " + repr(ast.literal_eval(args.ckw2v)) + blk[j + 1:]
blk += "\nCKW2_SELFTEST = " + (repr(ast.literal_eval(args.ckw2_selftest)) if args.ckw2_selftest else "[]") + "\n"
blk += "\nCKW_SELFTEST = " + (repr(ast.literal_eval(args.ckw_selftest)) if args.ckw_selftest else "[]") + \
    "  # (K1, K2) ckw pairs the prepare self-test runs besides the tuned ones\n"

# 1) ckw block before the ck choice helper
rep("def _ck_choice(state, T):", blk + "\n\ndef _ck_choice(state, T):")

# 2) one module: ck + ckw sources, sm_90a on Hopper (wgmma), ckw variant table
rep('''    src = _CK_CUDA.replace("@@VARIANTS@@", "\\n".join(lines))
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]''',
    '''    src = _CK_CUDA.replace("@@VARIANTS@@", "\\n".join(lines)) + _ckw_source() + (_ckw2_source() if CKW2_VARIANTS else "")
    garch = arch + ("a" if major == 9 else "")  # wgmma needs sm_90a (same SASS for the ck kernels)
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]''')
rep('''            cuda_sources=src + "\\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\\n" + _CK_PYBIND + "\\n}\\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",''',
    '''            cuda_sources=src + "\\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\\n" + _CK_PYBIND + _CKW_PYBIND + (_CKW2_PYBIND if CKW2_VARIANTS else "") +
            "\\n}\\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",''')
rep('''    _CK["ext"] = ext
    return ext''', '''    occw = []
    for i in range(ext.ckw_num_variants()):
        info = list(ext.ckw_variant_info(i))
        occw.append(ext.ckw_prepare_variant(i) if (CKW_SMEM_LOCAL is None or info[5] <= CKW_SMEM_LOCAL) else 0)
    _CKW["occ"] = occw
    occ2 = []
    for i in range(ext.ckw2_num_variants() if CKW2_VARIANTS else 0):
        info = list(ext.ckw2_variant_info(i))
        occ2.append(ext.ckw2_prepare_variant(i) if (CKW_SMEM_LOCAL is None or info[5] <= CKW_SMEM_LOCAL) else 0)
    _CKW["occ2"] = occ2
    if CKW2_VARIANTS:
        print("[ckw2] " + " ".join(
            f"#{i}{CKW2_VARIANTS[i]}:{ext.ckw2_variant_info(i)[6]}r{ext.ckw2_variant_info(i)[7]}L"
            f"/{ext.ckw2_variant_info(i)[5] // 1024}KB/occ{occ2[i]}" for i in range(len(CKW2_VARIANTS))), flush=True)
    print(f"[ckw] sm_{garch} " + " ".join(
        f"#{i}{CKW_VARIANTS[i]}:{ext.ckw_variant_info(i)[6]}r{ext.ckw_variant_info(i)[7]}L"
        f"/{ext.ckw_variant_info(i)[5] // 1024}KB/occ{occw[i]}" for i in range(len(CKW_VARIANTS))), flush=True)
    _CK["ext"] = ext
    return ext''')

# 3) the hybrid: "w" choices go through ckw (if it passed its self-test), else the ck / fx path of the bucket
rep('''def _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv):''', '''def _cky(x, lidc, state, thr, ckv, nsm=0):
    if ckv[0] == "w":
        return _ckw_y(x, lidc, state, thr, ckv[1], ckv[2], nsm=nsm)
    if ckv[0] == "w2":
        return _ckw2_y(x, lidc, state, thr, ckv[1], ckv[2], nsm=nsm)
    return _ck_y(x, lidc, state, thr, ckv[0], ckv[1], nsm=nsm)


def _moe_hybrid_ck(x, topk_w, lid, state, choice, ckv):''')
rep('''    thr = ckv[2] if len(ckv) > 2 else choice[1]
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if thr >= T:
        yc, posc = _ck_y(x, lid, state, thr, ckv[0], ckv[1])''', '''    nv = 3 if ckv[0] in ("w", "w2") else 2
    thr = ckv[nv] if len(ckv) > nv else choice[1]
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    if thr >= T:
        yc, posc = _cky(x, lid, state, thr, ckv)''')
rep('''            yc, posc = _ck_y(x, lidc, state, thr, ckv[0], ckv[1], nsm=ov)''',
    '''            yc, posc = _cky(x, lidc, state, thr, ckv, nsm=ov)''')
rep('''        yc, posc = _ck_y(x, lidc, state, thr, ckv[0], ckv[1])
    _wsum_hc_kernel''', '''        yc, posc = _cky(x, lidc, state, thr, ckv)
    _wsum_hc_kernel''')
rep('''    if f != "none":
        return f
    return state["tuned"].get(("ck", _t_bucket(T)))''', '''    if f != "none":
        return f
    c = state["tuned"].get(("ck", _t_bucket(T)))
    if c is not None and c[0] in ("w", "w2") and tuple(c[:3]) not in state.get("ckw_good", ()):
        c = state["tuned"].get(("ck_nw", _t_bucket(T)))  # the bucket's path without ckw (r9_f2)
    return c''')

# 3b) the ck self-test runs only ck (integer) pairs: tuned "w"/"w2" choices are ckw's (self-tested in _ckw_prepare);
# the bucket's ck fallback ("ck_nw") is a ck pair too
rep('''        for vi in sorted({v for k, v in state["tuned"].items() if k[0] == "ck"} | set(CK_SELFTEST)):''',
    '''        for vi in sorted({tuple(v) for k, v in state["tuned"].items() if k[0] in ("ck", "ck_nw") and not isinstance(v[0], str)}
                         | set(CK_SELFTEST)):''')

# 4) prepare: repack + self-test ckw after ck (own flag; ck stays usable if ckw fails)
rep('''    state["cnt"].zero_()
    print(f"[ck] self-test ok, worst rel err {worst:.2e}", flush=True)''', '''    state["cnt"].zero_()
    print(f"[ck] self-test ok, worst rel err {worst:.2e}", flush=True)
    state["ckw_ok"] = False
    t_w = time.time()
    try:
        _ckw_prepare(state)
    except Exception as e:  # noqa: BLE001
        state["ckw_ok"] = False
        for k in ("kw_w13_q", "kw_w13_s", "kw_w2_q", "kw_w2_s"):
            state.pop(k, None)
        print(f"[ckw] unavailable ({type(e).__name__}): {str(e)[:400]}", flush=True)
    print(f"[ckw] prepare {time.time() - t_w:.1f}s ok={state['ckw_ok']}", flush=True)


def _ckw_prepare(state):
    """Lossless natural-k repack of the 32 local experts + self-test of every tuned / listed ckw pair against the
    torch reference (hybrid thr 128 and all-ckw), T=1100 / 3000."""
    rp = _ckw_repack(state["_weights"], 0, N_LOCAL)
    for k in ("w13_nrb", "w2_nrb"):
        state["kw_" + k] = rp[k]
    want1 = bool(CKW_SELFTEST) or any(k[0] == "ck" and v[0] == "w" for k, v in state["tuned"].items())
    want2 = bool(CKW2_SELFTEST) or any(k[0] == "ck" and v[0] == "w2" for k, v in state["tuned"].items())
    for nm in ("w13", "w2"):
        if want2:
            qb, sb = [], []
            for e in range(N_LOCAL):
                a_, b_ = _ckw2_layout(rp[nm + "_q"][e], rp[nm + "_s"][e])
                qb.append(a_)
                sb.append(b_)
            state["kw2_" + nm + "_q"] = torch.stack(qb).contiguous()
            state["kw2_" + nm + "_s"] = torch.stack(sb).contiguous()
            del qb, sb
        if want1:
            state["kw_" + nm + "_q"] = rp[nm + "_q"]
            state["kw_" + nm + "_s"] = rp[nm + "_s"]
    del rp
    torch.cuda.empty_cache()
    state["kw2_err"] = torch.zeros(4, dtype=torch.int32, device=state["fx_zrow"].device)
    dev = state["fx_zrow"].device
    gen = torch.Generator(device=dev).manual_seed(31)
    pairs = sorted({tuple(v[:3]) for k, v in state["tuned"].items() if k[0] == "ck" and v[0] in ("w", "w2")} |
                   {("w",) + tuple(p) for p in CKW_SELFTEST} | {("w2",) + tuple(p) for p in CKW2_SELFTEST})
    bad = {}
    worst = 0.0
    for T, counts in ((1100, (470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2)),
                      (3000, (1819, 922, 762, 128, 127, 100, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1))):
        lid, w, cnt = _lab_routing(T, counts, gen, dev)
        state["cnt"].zero_()
        state["cnt"][:N_LOCAL].copy_(cnt)
        x = (torch.randn((T, D_EXPERT), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
        ref = _moe_reference(x, w, lid, state)
        for p in pairs:
            occ = _CKW["occ"] if p[0] == "w" else _CKW["occ2"]
            if occ[p[1]] <= 0 or occ[p[2]] <= 0:
                bad[p] = "nofit"
                continue
            for thr in (128, 1 << 20):
                if p in bad:
                    break
                try:
                    out = _moe_hybrid_ck(x, w, lid, state, ("hf", 128, (128, 256, 2, 0), (128, 256, 1, 0), "b256"),
                                         p + (thr,))
                    torch.cuda.synchronize()
                    err = _rel(out, ref)
                    fin = bool(torch.isfinite(out).all())
                    if p[0] == "w2" and int(state["kw2_err"].max()) != 0:
                        bad[p] = f"pipeline timeout T={T} thr {thr}"
                        state["kw2_err"].zero_()
                    elif not (err < 2e-2) or not fin:
                        bad[p] = f"T={T} thr {thr} rel err {err:.3e} finite={fin}"
                    else:
                        worst = max(worst, err)
                except Exception as ex:  # noqa: BLE001
                    bad[p] = f"{type(ex).__name__}: {str(ex)[:120]}"
        del x, ref, lid, w
    state["cnt"].zero_()
    state["ckw_bad"] = bad
    good = [p for p in pairs if p not in bad]
    state["ckw_good"] = set(good)
    state["ckw_ok"] = any(p[0] == "w" for p in good) and not any(p[0] == "w" for p in bad)
    state["ckw2_ok"] = any(p[0] == "w2" for p in good) and not any(p[0] == "w2" for p in bad)
    for p, m in bad.items():
        print(f"[ckw] self-test FAIL {p}: {m}", flush=True)
    print(f"[ckw] self-test ok {good}, worst rel err {worst:.2e}; ckw_ok={state['ckw_ok']} ckw2_ok={state['ckw2_ok']}",
          flush=True)''')

# the repack needs the raw expert tensors: keep a reference during prepare only
rep('''    state["ck_ok"] = False
    if state.get("fx_ok") and state["fx_sf_fast"] and (LAB or any(k[0] == "ck" for k in state["tuned"])):''',
    '''    state["ck_ok"] = False
    state["_weights"] = weights
    if state.get("fx_ok") and state["fx_sf_fast"] and (LAB or any(k[0] == "ck" for k in state["tuned"])):''')
rep('''        print(f"[ck] prepare {time.time() - t_ck:.1f}s ok={state['ck_ok']}", flush=True)
        torch.cuda.empty_cache()''', '''        print(f"[ck] prepare {time.time() - t_ck:.1f}s ok={state['ck_ok']}", flush=True)
        torch.cuda.empty_cache()
    state.pop("_weights", None)''')

tuned = ast.literal_eval(args.tuned)
if tuned:
    i = src.index("\nTUNED: dict = {") + 1
    j = src.index("\n", i)
    d = ast.literal_eval(src[i + len("TUNED: dict = "):j])
    for k, v in tuned.items():
        if v is None:
            d.pop(k, None)
        else:
            d[k] = v
    src = src[:i] + "TUNED: dict = " + repr(d) + src[j:]
if args.lab:
    src += "\n\n" + open(args.lab).read()
if args.doc:
    src = src.replace('"""', '"""' + args.doc + "\n", 1)
open(args.out, "w").write(src)
print("wrote", args.out, len(src))
