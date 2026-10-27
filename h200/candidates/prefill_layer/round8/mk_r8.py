"""Round 8: build a prefill candidate from cand_r6_f2.py (board 1.376x).
Adds (default plan = f2 behaviour unless the table says otherwise):
  * dequant cfg of length 4 (rows, K, warps, P): persistent hot-expert-only dequant (P programs per SM loop over the
    row/K tiles of the experts with cnt > 0; no early-exit CTAs for the cold / untouched experts); bit-exact with the
    grid kernel (same _load_w decode, same stores).
  * per-bucket dequant cfg: TUNED[("deq_cfg", tb)] overrides TUNED[("deq_cfg",)].
  * boundary pair "rc" (TUNED[("bnd", tb)] == "rc"): boundary 1 stores h + rs[t] only (no s1), boundary 2 recomputes
    s1 = alpha1 * s + beta1 * a * rs from s and a (22 instead of 24 B per element; 1-D layout as the shipped kernel).
usage: python mk_r8.py OUT.py [--tuned "<dict literal merged into TUNED>"] [--lab LABFILE] [--doc TEXT]"""
import argparse
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tuned", default="{}")
ap.add_argument("--fallback", default="{}")
ap.add_argument("--lab", default="")
ap.add_argument("--doc", default="")
ap.add_argument("--minimal", action="store_true", help="frozen file: no pre-gather / recompute-boundary code")
args = ap.parse_args()

src = open(os.path.join(PF, "cand_r6_f2.py")).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:80])
    src = src.replace(old, new)


def rep_opt(old, new, count=1):
    """optional feature (pre-gather / recompute boundary): left out of --minimal (frozen) files"""
    if not args.minimal:
        rep(old, new, count)


# ---- persistent hot-only dequant + per-bucket cfg
rep('''def _dequant(wr, ws, out, cfg=DEQ_DEFAULT, counts=None):
    """counts: [E] int32 routes per expert of this call (device); experts without routes are skipped."""
    br, bk, nw = cfg
''', '''@triton.jit
def _dequant_p_kernel(w_ptr, sf_ptr, out_ptr, cnt_ptr, K, RPE, NPROG, BR: tl.constexpr, BK: tl.constexpr,
                      ASM: tl.constexpr, E: tl.constexpr):
    """Persistent _dequant_kernel over the experts with cnt[e] > 0 only: work item = (j-th such expert, row tile,
    K tile), K fastest; NPROG programs stride over the items. Same decode and stores as _dequant_kernel (bit-exact)."""
    pid = tl.program_id(0)
    ee = tl.arange(0, E)
    hot = tl.load(cnt_ptr + ee) > 0
    hi = hot.to(tl.int32)
    rank = tl.cumsum(hi, 0) - 1
    nhot = tl.sum(hi, 0)
    KT = K // BK
    per_e = (RPE // BR) * KT
    total = nhot * per_e
    for it in range(pid, total, NPROG):
        j = it // per_e
        rem = it - j * per_e
        e = tl.sum(tl.where(hot & (rank == j), ee, 0), 0)
        r0 = e * RPE + (rem // KT) * BR
        k0 = (rem % KT) * BK
        rows = (r0 + tl.arange(0, BR)).to(tl.int64)
        w = _load_w(w_ptr, sf_ptr, rows, k0, K // 2, K // 16, BK, ASM)
        tl.store(out_ptr + rows[:, None] * K + (k0 + tl.arange(0, BK))[None, :], w)


def _deq_cfg_for(state, T):
    """dequant cfg of this call: a LAB override, else the bucket's TUNED entry, else the global one."""
    f = state.get("deq_force")
    if f is not None:
        return f
    return state["tuned"].get(("deq_cfg", _t_bucket(T)), state.get("deq_cfg", DEQ_DEFAULT))


def _dequant(wr, ws, out, cfg=DEQ_DEFAULT, counts=None):
    """counts: [E] int32 routes per expert of this call (device); experts without routes are skipped.
    cfg (rows, K, warps) = grid kernel; (rows, K, warps, P) = persistent kernel, P programs per SM (needs counts)."""
    if len(cfg) == 4 and counts is not None:
        br, bk, nw, pp = cfg
        rows = wr.shape[0] * wr.shape[1]
        k = wr.shape[2] * 2
        nprog = pp * _num_sms(wr.device)
        _dequant_p_kernel[(nprog,)](wr.view(rows, k // 2), ws.view(rows, k // 16), out.view(rows, k), counts, k,
                                    wr.shape[1], nprog, BR=br, BK=bk, ASM=True, E=wr.shape[0], num_warps=nw)
        return
    br, bk, nw = cfg[:3]
''')
rep('''NUM_SMS = 132
''', '''NUM_SMS = 132
_NSM = {}
_PREP_T0 = [0.0]  # prepare() start (wall clock), for the LAB's time guard


def _num_sms(dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NSM:
        _NSM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NSM[i]
''')
rep('''    if not predeq:
        dc = state.get("deq_cfg", DEQ_DEFAULT)
        _dequant(state["w13r"], state["w13s"], state["scratch13"], dc, cnt)''',
    '''    if not predeq:
        dc = _deq_cfg_for(state, T)
        _dequant(state["w13r"], state["w13s"], state["scratch13"], dc, cnt)''')

# ---- per-bucket num_warps of the small row kernels: TUNED[("nw", tb)] = {"rownorm": .., "wsum": .., "qkpost": ..,
# "onorm": ..} (missing keys: the shipped values 8 / 8 / 4 / 4)
rep('''def _deq_cfg_for(state, T):''', '''def _kwarps(state, T, name, default):
    """num_warps of a small row kernel for this call's T bucket (TUNED[("nw", bucket)][name], else the default)."""
    return state["tuned"].get(("nw", _t_bucket(T)), {}).get(name, default)


def _deq_cfg_for(state, T):''')
rep('''                          POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, CMAP=C < T, num_warps=8)''',
    '''                          POST_NORM_EPS, H=D_EXPERT, TOPK_=TOPK, CMAP=C < T, num_warps=_kwarps(state, T, "wsum", 8))''')
rep('''                         ROPE=rope, NQ=HQ, NKV=HKV, D=HD, QKVW=qkv.shape[1], num_warps=4)
    attn = _attention(q8, data, cfg, plan["attn"])''', '''                         ROPE=rope, NQ=HQ, NKV=HKV, D=HD, QKVW=qkv.shape[1], num_warps=_kwarps(state, T, "qkpost", 4))
    attn = _attention(q8, data, cfg, plan["attn"])''')
rep('''    _onorm_kernel[(T,)](attn, qkv, o, RMS_EPS, NQ=HQ, D=HD, QKVW=qkv.shape[1], GOFF=HQ * HD + 2 * HKV * HD,
                        num_warps=4)''', '''    _onorm_kernel[(T,)](attn, qkv, o, RMS_EPS, NQ=HQ, D=HD, QKVW=qkv.shape[1], GOFF=HQ * HD + 2 * HKV * HD,
                        num_warps=_kwarps(state, T, "onorm", 4))''')
rep('''    _rownorm_kernel[(T,)](p, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT, num_warps=8)''',
    '''    _rownorm_kernel[(T,)](p, state["pre_expert_w"], pn, RMS_EPS, H=D_EXPERT, num_warps=_kwarps(state, T, "rownorm", 8))''')


# ---- quack GEMM1 on a pre-gathered A (G1 cfg 5th element = 1): one copy kernel puts each hot route's token row in
# its expert segment (rows < cu[E] only), GEMM1 then loads A by TMA instead of quack's cp.async gather warps
rep('''def _qcfg(c):''', '''@triton.jit
def _qgather_kernel(x_ptr, idx_ptr, cu_ptr, out_ptr, E: tl.constexpr, K: tl.constexpr, BR: tl.constexpr):
    """out[r] = x[idx[r]] for the rows r < cu[E] (the routes of the call's segments); other rows untouched."""
    r0 = tl.program_id(0) * BR
    total = tl.load(cu_ptr + E)
    if r0 < total:
        rows = r0 + tl.arange(0, BR)
        m = rows < total
        src = tl.load(idx_ptr + rows, mask=m, other=0).to(tl.int64)
        c = tl.arange(0, K)
        v = tl.load(x_ptr + src[:, None] * K + c[None, :], mask=m[:, None], other=0.0)
        tl.store(out_ptr + rows.to(tl.int64)[:, None] * K + c[None, :], v, mask=m[:, None])


def _qcfg(c):''')
rep('''    post = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    # B's N = [gate rows; up rows] (the scratch's natural order): concat_layout pairs gate i with up i
    _q_g1_epi(x, state["q_b13"], None, out={"postact": post}, store_d=False, tuned=False, config=_qcfg(choice[1]),
              cu_seqlens_m=cu, A_idx=idx, concat_layout=("B",), v=vrow)''', '''    post = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
    # B's N = [gate rows; up rows] (the scratch's natural order): concat_layout pairs gate i with up i
    if len(choice[1]) > 4 and choice[1][4]:  # pre-gathered A (rows past cu[E] are never read by GEMM1)
        xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _qgather_kernel[(triton.cdiv(n_routes, 4),)](x, idx, cu, xs, E=N_LOCAL, K=D_EXPERT, BR=4, num_warps=4)
        _q_g1_epi(xs, state["q_b13"], None, out={"postact": post}, store_d=False, tuned=False,
                  config=_qcfg(choice[1]), cu_seqlens_m=cu, concat_layout=("B",), v=vrow)
    else:
        _q_g1_epi(x, state["q_b13"], None, out={"postact": post}, store_d=False, tuned=False, config=_qcfg(choice[1]),
                  cu_seqlens_m=cu, A_idx=idx, concat_layout=("B",), v=vrow)''')

# ---- quack config tuple (tile_m, tile_n, cluster_m, pingpong[, pre-gather[, dynamic persistent[, swizzle]]])
rep('''def _qcfg(c):
    """(tile_m, tile_n, cluster_m, pingpong) -> GemmConfig (SM90, static persistent)."""
    return _QGemmConfig(tile_m=c[0], tile_n=c[1], cluster_m=c[2], cluster_n=1, pingpong=bool(c[3]),
                        is_dynamic_persistent=False, device_capacity=9)''', '''def _qcfg(c):
    """(tile_m, tile_n, cluster_m, pingpong[, pre-gather (GEMM1 only)[, dynamic persistent[, max swizzle]]]) ->
    GemmConfig (SM90; static persistent unless c[5]; dynamic needs a plain A, i.e. no quack gather)."""
    return _QGemmConfig(tile_m=c[0], tile_n=c[1], cluster_m=c[2], cluster_n=1, pingpong=bool(c[3]),
                        is_dynamic_persistent=bool(c[5]) if len(c) > 5 else False,
                        max_swizzle_size=c[6] if len(c) > 6 else 8, device_capacity=9)''')

# ---- recompute boundary pair
rep_opt('''@triton.jit
def _rownorm_kernel(''', '''@triton.jit
def _bnd1_rc_kernel(a_ptr, s_ptr, h_ptr, rs_ptr, alpha_ptr, beta_ptr, prew_ptr, eps_post, eps_pre, H: tl.constexpr):
    """Boundary 1 of the recompute pair: h = bf16(rmsnorm(s1) * pre_w) with s1 = alpha * s + beta * a * rs; stores h
    and rs[t] (FP32) only. Same arithmetic as _boundary_kernel(POSTW=False)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    b = tl.load(a_ptr + t * H + offs).to(tl.float32)
    rs = tl.rsqrt(tl.sum(b * b, 0) / H + eps_post)
    nb = b * rs
    sn = tl.load(alpha_ptr + offs) * tl.load(s_ptr + t * H + offs) + tl.load(beta_ptr + offs) * nb
    r = tl.rsqrt(tl.sum(sn * sn, 0) / H + eps_pre)
    tl.store(h_ptr + t * H + offs, (sn * r * (1.0 + tl.load(prew_ptr + offs).to(tl.float32))).to(tl.bfloat16))
    tl.store(rs_ptr + t, rs)


@triton.jit
def _bnd2_rc_kernel(f_ptr, a_ptr, rs_ptr, s_ptr, out_ptr, sout_ptr, alpha1_ptr, beta1_ptr, alpha2_ptr, beta2_ptr,
                    postw_ptr, prew_ptr, eps_post, eps_pre, H: tl.constexpr):
    """Boundary 2 of the recompute pair: s1 recomputed from s, a and rs (bit-identical to boundary 1's), then
    _boundary_kernel(POSTW=True) on (f, s1)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    nb1 = tl.load(a_ptr + t * H + offs).to(tl.float32) * tl.load(rs_ptr + t)
    s1 = tl.load(alpha1_ptr + offs) * tl.load(s_ptr + t * H + offs) + tl.load(beta1_ptr + offs) * nb1
    b = tl.load(f_ptr + t * H + offs).to(tl.float32) * (1.0 + tl.load(postw_ptr + offs).to(tl.float32))
    nb = b * tl.rsqrt(tl.sum(b * b, 0) / H + eps_post)
    sn = tl.load(alpha2_ptr + offs) * s1 + tl.load(beta2_ptr + offs) * nb
    tl.store(sout_ptr + t * H + offs, sn)
    r = tl.rsqrt(tl.sum(sn * sn, 0) / H + eps_pre)
    tl.store(out_ptr + t * H + offs, (sn * r * (1.0 + tl.load(prew_ptr + offs).to(tl.float32))).to(tl.bfloat16))


@triton.jit
def _rownorm_kernel(''')
rep_opt('''    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary_kernel[(T,)](a, data["stream"], h, s1, state["alpha1"], state["beta1"], state["alpha1"],
                           state["pre_ffn_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=False, num_warps=16)
''', '''    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    bnd = plan.get("bnd", ("old", 16))
    if bnd[0] == "rc":  # recompute pair: no s1 store, boundary 2 recomputes it from s, a and rs
        rs1 = torch.empty((T,), dtype=torch.float32, device=dev)
        _bnd1_rc_kernel[(T,)](a, data["stream"], h, rs1, state["alpha1"], state["beta1"], state["pre_ffn_w"],
                              POST_NORM_EPS, RMS_EPS, H=HIDDEN, num_warps=bnd[1])
    else:
        s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        _boundary_kernel[(T,)](a, data["stream"], h, s1, state["alpha1"], state["beta1"], state["alpha1"],
                               state["pre_ffn_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=False, num_warps=bnd[1])
''')
rep_opt('''    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    _boundary_kernel[(T,)](f, s1, hidden, s2, state["alpha2"], state["beta2"], state["post_ffn_w"],
                           state["next_pre_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=16)
''', '''    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    if bnd[0] == "rc":
        _bnd2_rc_kernel[(T,)](f, a, rs1, data["stream"], hidden, s2, state["alpha1"], state["beta1"], state["alpha2"],
                              state["beta2"], state["post_ffn_w"], state["next_pre_w"], POST_NORM_EPS, RMS_EPS,
                              H=HIDDEN, num_warps=bnd[1])
    else:
        _boundary_kernel[(T,)](f, s1, hidden, s2, state["alpha2"], state["beta2"], state["post_ffn_w"],
                               state["next_pre_w"], POST_NORM_EPS, RMS_EPS, H=HIDDEN, POSTW=True, num_warps=bnd[1])
''')
rep_opt('''    return dict(moe=moe, attn=attn, router=tuned.get(("router", tb), "two"), side=tuned.get(("side", tb), True),
                deqside=tuned.get(("deqside", tb), False))''',
    '''    return dict(moe=moe, attn=attn, router=tuned.get(("router", tb), "two"), side=tuned.get(("side", tb), True),
                deqside=tuned.get(("deqside", tb), False), bnd=tuned.get(("bnd", tb), ("old", 16)))''')

rep('''def prepare(weights):
    dev = weights["qkv_gate"].device
''', '''def prepare(weights):
    _PREP_T0[0] = time.time()
    dev = weights["qkv_gate"].device
''')

# ---- tables
tuned_add = ast.literal_eval(args.tuned)
fb_add = ast.literal_eval(args.fallback)
i = src.index("\nTUNED: dict = ")
j = src.index("\n", i + 1)
tuned = ast.literal_eval(src[i + len("\nTUNED: dict = "):j])
tuned.update(tuned_add)
src = src[:i] + "\nTUNED: dict = " + repr(tuned) + src[j:]
i = src.index("\nFALLBACK: dict = ")
j = src.index("\n", i + 1)
fb = ast.literal_eval(src[i + len("\nFALLBACK: dict = "):j])
fb.update(fb_add)
src = src[:i] + "\nFALLBACK: dict = " + repr(fb) + src[j:]

if args.lab:
    lab = open(os.path.join(HERE, args.lab)).read()
    rep("\nLAB = False\n", "\n" + lab + "\n")
if args.doc:
    rep('BF16 norm weights as given (1 + w formed in FP32 in-kernel). prepare() does no timing',
        'BF16 norm weights as given (1 + w formed in FP32 in-kernel). prepare() does no timing')
    rep('"""\nfrom __future__ import annotations', args.doc.rstrip() + '\n"""\nfrom __future__ import annotations')
open(args.out, "w").write(src)
print("wrote", args.out, "TUNED moe/deq/bnd:", {k: v for k, v in tuned.items() if k[0] in ("moe", "deq_cfg", "bnd")})
