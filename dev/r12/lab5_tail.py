# ======== appended: r12 lab 5 (dev/r12/lab5_tail.py). prepare() only.
# E1 12-bit lskc with a WK template, and B5 24-bit router. Does not write state["table"]
# and does not replace kernel_fn. A LABWIN is the worse of the two rotated orders <= 0.97,
# with a poison replay and the one-hot probe rows clean.

import hashlib
import tempfile

_L5_KEEP = 0.97
_L5_STOP = 280.0
# (NB, RBW, D, MINB, WK). Ids 1..12. Separate binary from the stock lskc variants.
_L5_VARS = {
    1: (1, 2, 2, 2, 2),
    2: (1, 4, 1, 2, 2),
    3: (1, 4, 1, 2, 1),
    4: (2, 4, 1, 2, 2),
    5: (2, 2, 2, 2, 2),
    6: (4, 2, 1, 2, 4),
    7: (4, 4, 1, 1, 2),
    8: (2, 1, 2, 2, 4),
    9: (4, 1, 1, 2, 4),
    10: (1, 2, 2, 2, 4),
    11: (1, 1, 2, 2, 2),
    12: (1, 1, 2, 2, 4),
}
# (name, layer, m, var, S, evict). o m=32 cannot use NB=1 (tiles 2/3/1/10): max m is 16.
# Those four are listed so the log shows the skip. m=32 uses tiles 4/5/6/7.
_L5_E1 = (
    ("o1-v2", "o", 1, 2, 1, 1),
    ("o1-v3", "o", 1, 3, 1, 1),
    ("o1-v1", "o", 1, 1, 1, 1),
    ("o1-v10", "o", 1, 10, 1, 1),
    ("o8-v2", "o", 8, 2, 1, 1),
    ("o8-v3", "o", 8, 3, 1, 1),
    ("o8-v1", "o", 8, 1, 1, 1),
    ("o8-v10", "o", 8, 10, 1, 1),
    ("o16-v2", "o", 16, 2, 1, 1),
    ("o16-v3", "o", 16, 3, 1, 1),
    ("o16-v1", "o", 16, 1, 1, 1),
    ("o16-v10", "o", 16, 10, 1, 1),
    ("o32-v2", "o", 32, 2, 1, 1),
    ("o32-v3", "o", 32, 3, 1, 1),
    ("o32-v1", "o", 32, 1, 1, 1),
    ("o32-v10", "o", 32, 10, 1, 1),
    ("o32-v4", "o", 32, 4, 1, 1),
    ("o32-v5", "o", 32, 5, 1, 1),
    ("o32-v6", "o", 32, 6, 1, 1),
    ("o32-v7", "o", 32, 7, 1, 1),
    ("q32-v6", "qkv_gate", 32, 6, 1, 1),
    ("q32-v7", "qkv_gate", 32, 7, 1, 1),
    ("q32-v8", "qkv_gate", 32, 8, 1, 1),
    ("q32-v9", "qkv_gate", 32, 9, 1, 1),
    ("u1-v11", "unpooler", 1, 11, 1, 1),
    ("u1-v12", "unpooler", 1, 12, 1, 1),
    ("u1-v1", "unpooler", 1, 1, 1, 1),
    ("u1-v2", "unpooler", 1, 2, 1, 1),
    ("u8-v11", "unpooler", 8, 11, 1, 1),
    ("u8-v1", "unpooler", 8, 1, 1, 1),
    ("u8-v2", "unpooler", 8, 2, 1, 1),
)
# (name, m, var, S, evict). Same geometries as the plain lsk router route.
_L5_B5 = (
    ("r1", 1, 10, 8, 0),
    ("r8", 8, 10, 8, 1),
    ("r16", 16, 12, 8, 1),
    ("r32", 32, 13, 8, 1),
)
_L5_B5_SPEC = {10: (1, 1, 2, 2), 12: (2, 1, 2, 2), 13: (4, 1, 1, 2)}
_L5_E1MOD = {"mod": None, "err": None}
_L5_B5MOD = {"mod": None, "err": None}
_L5_B5_SRC = ""  # filled when this tail is concatenated into cand_r12_lab5.py


def _l5_lim():
    # Smoke only lengthens the local stop. The judge path (env unset) stays at 280 s.
    if os.environ.get("R12_LAB5_SMOKE") == "1":
        return {"reps": 2, "e1": _L5_E1[:1], "b5": _L5_B5[:1], "stop": 600.0}
    return {"reps": 12, "e1": _L5_E1, "b5": _L5_B5, "stop": _L5_STOP}


def _l5_e1_src():
    src = _LSK_SRC
    wk = "constexpr int WK = 8;  // warps per CTA, all splitting K\n\n"
    if src.count(wk) != 1:
        raise RuntimeError("WK constexpr not unique")
    src = src.replace(wk, "// e1: WK is a template parameter, not a constexpr of 8.\n\n", 1)
    repls = [
        (
            "template <int NB, int RBW, bool COMP>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
            "template <int NB, int RBW, bool COMP, int WK>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint launch(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint launch(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint occupancy(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint occupancy(",
        ),
    ]
    for old, new in repls:
        if src.count(old) != 1:
            raise RuntimeError("template site not unique")
        src = src.replace(old, new, 1)
    src = src.replace("smem_bytes<NB, RBW, COMP>(", "smem_bytes<NB, RBW, COMP, WK>(")
    src = src.replace(
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP>",
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP, WK>",
    )
    old_load = """  // COMP: this CTA's exception list (entry t -> thread t, row offsets -> threads 0..BN), held in registers through
  // the main loop and only consumed in the epilogue, so the loads overlap the weight stream.
  int ent = 0;
  int offv = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      if ((int)threadIdx.x < cap) ent = ldg_i(xent + gi * cap + threadIdx.x);
      if ((int)threadIdx.x <= BN) offv = ldg_i(xoff + gi * (BN + 1) + threadIdx.x);
    }
  }
"""
    if src.count(old_load) != 1:
        raise RuntimeError("register exception load not unique")
    src = src.replace(old_load, "  // e1: exception loads moved to the epilogue smem fill (strided).\n", 1)
    old_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      if ((int)threadIdx.x < cap) es[threadIdx.x] = ent;
      if ((int)threadIdx.x <= BN) os[threadIdx.x] = offv;
    }
  }
"""
    new_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      for (int t = (int)threadIdx.x; t < cap; t += WK * 32)
        es[t] = ldg_i(xent + gi * cap + t);
      for (int t = (int)threadIdx.x; t <= BN; t += WK * 32)
        os[t] = ldg_i(xoff + gi * (BN + 1) + t);
    }
  }
"""
    if src.count(old_fill) != 1:
        raise RuntimeError("smem exception fill not unique")
    src = src.replace(old_fill, new_fill, 1)
    macro = src.find("\n#define LSK_VARIANTS(X)")
    if macro < 0:
        raise RuntimeError("LSK_VARIANTS not found")
    head = src[:macro]
    lines = []
    for vid, (nb, rbw, d, mb, wk) in _L5_VARS.items():
        lines.append(f"  X({vid}, {nb}, {rbw}, {d}, false, {mb}, true, {wk})")
    variants = " \\\n".join(lines)
    tail = f"""
#define E1_VARIANTS(X) \\
{variants}

int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                  int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                  double neg_wa, int64_t stream) {{
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_, WK_) \\
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_, CP_, WK_>((const void*)wp, (const void*)x, (void*)out, \\
      (int)M, (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (const void*)xent, (const void*)xoff, (int)cap, \\
      (uint32_t)q4, (float)neg_wa, (cudaStream_t)stream);
  E1_VARIANTS(X)
#undef X
  return -1000;
}}
"""
    out = head + tail
    if "constexpr int WK" in out or "offv" in out or "int ent" in out:
        raise RuntimeError("transform left a WK=8 path in the source")
    if out.count("template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>") != 3:
        raise RuntimeError("WK template count")
    if "t += WK * 32" not in out:
        raise RuntimeError("strided load missing")
    return out


def _l5_build(src, cpp, fn, label, cache):
    if cache["mod"] is not None or cache["err"]:
        return cache["mod"]
    from torch.utils.cpp_extension import load_inline

    t0 = time.time()
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(src.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_{label}_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    cache["mod"] = load_inline(
        f"okc_{label}_{tag}", cpp, cuda_sources=src, functions=[fn],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir, with_cuda=True, verbose=False,
    )
    print(f"[lab5] {label} built in {time.time() - t0:.1f}s sm_{arch}", flush=True)
    return cache["mod"]


def _l5_e1_mod():
    try:
        cpp = (
            "int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, "
            "int64_t S, int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4, "
            "double neg_wa, int64_t stream);"
        )
        return _l5_build(_l5_e1_src(), cpp, "e1_launch", "e1", _L5_E1MOD)
    except Exception as e:  # noqa: BLE001
        _L5_E1MOD["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lab5] e1 build failed: {_L5_E1MOD['err'][:400]}", flush=True)
        return None


def _l5_b5_mod():
    try:
        if not _L5_B5_SRC:
            raise RuntimeError("b5 source empty")
        cpp = (
            "int64_t b5_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t rec, int64_t rcnt, "
            "int64_t M, int64_t N, int64_t K, int64_t S, int64_t evict, int64_t q, int64_t stream);"
        )
        return _l5_build(_L5_B5_SRC, cpp, "b5_launch", "b5", _L5_B5MOD)
    except Exception as e:  # noqa: BLE001
        _L5_B5MOD["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lab5] b5 build failed: {_L5_B5MOD['err'][:400]}", flush=True)
        return None


def _l5_legal(m, n, k, var, s):
    nb, rbw, _d, _mb, _wk = _L5_VARS[var]
    return m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _l5_geo(var, k, s):
    nb, rbw, d, _mb, wk = _L5_VARS[var]
    per = ((k // 64) // s + wk - 1) // wk
    return f"v{var} WK{wk} BN{rbw * 16} MT{nb * 8} D{d} S{s} ch{per}"


def _l5_probes_bf(x, out, refb):
    rows = [r for r in range(x.shape[0]) if int((x[r] != 0).sum()) == 1]
    if not rows:
        return False, "no probe"
    idx = torch.tensor(rows, device=out.device)
    if torch.equal(out[idx], refb[idx]):
        return True, f"probes {len(rows)}"
    return False, "probe"


def _l5_probes_f(x, out, ref):
    rows = [r for r in range(x.shape[0]) if int((x[r] != 0).sum()) == 1]
    if not rows:
        return False, "no probe"
    idx = torch.tensor(rows, device=out.device)
    diff = (out[idx].double() - ref[idx]).norm(dim=-1) / ref[idx].norm(dim=-1).clamp(min=1e-30)
    mx = float(diff.max())
    if mx > 1e-3:
        return False, f"probe {mx:.1e}"
    return True, f"probes {len(rows)}"


def _l5_capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        y = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    hold = {}
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hold["y"] = fn()
    return g, hold["y"] if hold["y"] is not None else y


def _l5_med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def _l5_paired(g_inc, g_cand, flush, reps):
    """12 reps, order rotates each rep. Adopt the worse of the two order medians."""
    recs = []
    for i in range(reps):
        cand_first = i % 2 == 1
        seq = ((g_cand, "c"), (g_inc, "i")) if cand_first else ((g_inc, "i"), (g_cand, "c"))
        got = {}
        for g, tag in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            got[tag] = (a, b)
        recs.append((cand_first, got))
    torch.cuda.synchronize()
    ratios, by = [], {False: [], True: []}
    tis, tcs = [], []
    for cand_first, got in recs:
        ti = got["i"][0].elapsed_time(got["i"][1]) * 1e3
        tc = got["c"][0].elapsed_time(got["c"][1]) * 1e3
        ratio = tc / ti if ti > 0 else 99.0
        ratios.append(ratio)
        by[cand_first].append(ratio)
        tis.append(ti)
        tcs.append(tc)
    worse = max(_l5_med(by[False]), _l5_med(by[True]))
    rs = sorted(ratios)
    n = len(rs)
    lo = rs[max(0, (n - 1) // 10)]
    hi = rs[min(n - 1, (n - 1) * 9 // 10)]
    return _l5_med(tis), _l5_med(tcs), worse, lo, hi


def _l5_poison(g, y, judge):
    y.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    return judge(y)


def _l5_e1_call(mod, var, x, lc, n, s, ev, out):
    m, k = x.shape
    _nb, rbw, _d, _mb, _wk = _L5_VARS[var]
    got = _lskc_exc(lc, rbw * 16, s)
    if got is None:
        raise RuntimeError(f"cap exceeded bn={rbw * 16}")
    ent, off, cap = got
    err = mod.e1_launch(
        var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, 0,
        ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"e1_launch {err}")
    return out


def _l5_pack(weights, layer, n, packs):
    key = (layer, n)
    if key in packs:
        return packs[key]
    w = weights[layer][:n].contiguous()
    lc, why = _lskc_pack(w)
    packs[key] = (lc, why)
    if lc is None:
        print(f"LABE1 pack {layer} n={n} FAIL {why}", flush=True)
    else:
        print(f"LABE1 pack {layer} n={n} q={lc['q']} exc={lc['nexc']} bytes={lc['planes'].numel()}", flush=True)
    return packs[key]


def _l5_e1_job(mod, weights, state, flush, reps, job, packs, t_start):
    name, layer, m, var, s, ev = job
    n = _n_for(layer, m, weights[layer].shape[0])
    k = int(weights[layer].shape[1])
    if not _l5_legal(m, n, k, var, s):
        nb = _L5_VARS[var][0]
        print(f"LABE1 {name} SKIP m={m} nb={nb} maxm={LSK_MAX_ROWS * nb * 8}", flush=True)
        return None
    lc, why = _l5_pack(weights, layer, n, packs)
    if lc is None:
        print(f"LABE1 {name} FAIL pack {why}", flush=True)
        return None
    x, _w, refb, rb, eb = _r12_ref(layer, m, n, weights)
    geo = _l5_geo(var, k, s)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    try:
        _l5_e1_call(mod, var, x, lc, n, s, ev, out)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"LABE1 {name} FAIL launch {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        return None
    ok, why = _r12_ok(out, refb, rb, eb, False)
    pok, pwhy = _l5_probes_bf(x, out, refb)
    if not (ok and pok):
        print(f"LABE1 {name} FAIL num {why} {pwhy} {geo}", flush=True)
        return None
    b = next(bb for bb in M_BUCKETS if m <= bb)
    inc_name = _fmt(state["table"][(layer, b)])

    def cand():
        return _l5_e1_call(mod, var, x, lc, n, s, ev, out)

    hold = {}

    def inc():
        hold["y"] = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, state)
        return hold["y"]

    g_c = g_i = None
    try:
        g_c, y_c = _l5_capture(cand)
        g_i, _y_i = _l5_capture(inc)
        okp, why_p = _l5_poison(g_c, y_c, lambda y: _l5_judge_bf(y, refb, rb, eb, x))
        if not okp:
            print(f"LABE1 {name} FAIL poison {why_p}", flush=True)
            return None
        ti, tc, worse, lo, hi = _l5_paired(g_i, g_c, flush, reps)
    except Exception as e:  # noqa: BLE001
        print(f"LABE1 {name} FAIL time {type(e).__name__}: {str(e)[:140]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            print(f"LABE1 {name} device dead", flush=True)
            return "dead"
        return None
    finally:
        del g_c, g_i
    pct = 100.0 * (1.0 - worse)
    print(f"LABE1 {name} {tc:.2f} {worse:.4f} ci=[{lo:.4f},{hi:.4f}] inc={ti:.2f} {geo} {inc_name}",
          flush=True)
    if worse <= _L5_KEEP:
        print(f"LABWIN E1 {layer} {m} {pct:.2f} {name} {geo} ratio={worse:.4f} ci=[{lo:.4f},{hi:.4f}]",
              flush=True)
        return (worse, layer, m, var, s, ev, geo, lo, hi)
    return None


def _l5_judge_bf(y, refb, rb, eb, x):
    ok, why = _r12_ok(y, refb, rb, eb, False)
    if not ok:
        return False, why
    return _l5_probes_bf(x, y, refb)


def _l5_window_q(hi7):
    hist = torch.bincount(hi7.reshape(-1), minlength=128)
    cum = torch.cat([hist.new_zeros(1), hist.cumsum(0)])
    qs = torch.arange(0, 121, device=hi7.device)
    cover = cum[qs + 8] - cum[qs]
    return int(qs[int(cover.argmax())])


def _l5_to_packed(v):
    n, k = v.shape
    x = v.reshape(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    return x.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().reshape(n // 16, k // 64, 4, 32, 8)


def _l5_encode_router(w):
    """24-bit hi/lo. None if any (16, 64) chunk has more than 8 escapes."""
    if w.dtype != torch.float32 or w.dim() != 2:
        return None
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hb = hi.view(torch.int16).to(torch.int32) & 0xFFFF
    lb = lo.view(torch.int16).to(torch.int32) & 0xFFFF
    exp_h = (hb >> 7) & 0xFF
    exp_l = (lb >> 7) & 0xFF
    hi7 = exp_h >> 1
    q = _l5_window_q(hi7)
    j = exp_h.to(torch.int32) - exp_l.to(torch.int32) - 8
    ok = (hi7 >= q) & (hi7 < q + 8) & (j >= 0) & (j <= 15)
    code = (
        (exp_h & 1) | ((hi7 - q) << 1) | ((hb & 0x7F) << 4)
        | (((hb >> 15) & 1) << 11) | (((lb >> 15) & 1) << 12)
        | ((j & 0xF) << 13) | ((lb & 0x7F) << 17)
    )
    code = torch.where(ok, code, torch.zeros_like(code))
    pc = _l5_to_packed(code)
    planes = torch.stack([(pc & 0xFF), ((pc >> 8) & 0xFF), ((pc >> 16) & 0xFF)], dim=3).to(torch.uint8).contiguous()
    esc = ~_l5_to_packed(ok)
    cnt = esc.sum(dim=(2, 3, 4))
    if int(cnt.max()) > 8:
        return None
    rb_n, ch_n = cnt.shape
    ng = rb_n * ch_n
    rec = torch.zeros((ng, 8, 2), dtype=torch.int32, device=w.device)
    counts = cnt.reshape(ng).to(torch.int32).contiguous()
    idx = esc.nonzero(as_tuple=False)
    if idx.numel():
        ph, pl = _l5_to_packed(hb), _l5_to_packed(lb)
        ii = idx[:, 0] * ch_n + idx[:, 1]
        key = (idx[:, 2] << 8) | (idx[:, 3] << 3) | idx[:, 4]
        hi_e = ph[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        lo_e = pl[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        order = torch.argsort(ii.to(torch.int64) * 2048 + key.to(torch.int64))
        ii, key, hi_e, lo_e = ii[order], key[order], hi_e[order], lo_e[order]
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(ii.shape[0], device=ii.device) - start[ii]
        rec[ii, pos, 0] = (key.to(torch.int32) | (hi_e.to(torch.int32) << 16))
        rec[ii, pos, 1] = lo_e.to(torch.int32)
    return {"planes": planes, "q": q, "rec": rec, "count": counts, "nexc": int((~ok).sum())}


def _l5_b5_call(mod, var, x, blob, n, s, ev, out):
    m, k = x.shape
    err = mod.b5_launch(
        var, blob["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), blob["rec"].data_ptr(),
        blob["count"].data_ptr(), m, n, k, s, ev, blob["q"], torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"b5_launch {err}")
    return out


def _l5_b5_job(mod, weights, state, flush, reps, blob, job):
    name, m, var, s, ev = job
    w = weights["router"]
    n, k = int(w.shape[0]), int(w.shape[1])
    nb, rbw, _d, _mb = _L5_B5_SPEC[var]
    if m > LSK_MAX_ROWS * nb * 8 or n % (rbw * 16) or k % 64:
        print(f"LABB5 {name} SKIP", flush=True)
        return None
    gen = torch.Generator(device=w.device).manual_seed(7000 + m)
    x = _synthetic_x(m, k, gen, w.device)
    ref = x.double() @ w.double().T
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    try:
        _l5_b5_call(mod, var, x, blob, n, s, ev, out)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"LABB5 {name} FAIL launch {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        return None

    def judge(y):
        if y.dtype != torch.float32 or not bool(torch.isfinite(y).all()):
            return False, "bad output"
        ec = float((y.double() - ref).norm() / ref.norm().clamp(min=1e-30))
        if ec > 1e-4:
            return False, f"err {ec:.1e}"
        return _l5_probes_f(x, y, ref)

    ok, why = judge(out)
    if not ok:
        print(f"LABB5 {name} FAIL num {why}", flush=True)
        return None
    b = next(bb for bb in M_BUCKETS if m <= bb)
    inc_name = _fmt(state["table"][("router", b)])

    def cand():
        return _l5_b5_call(mod, var, x, blob, n, s, ev, out)

    def inc():
        return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "router"}}, state)

    g_c = g_i = None
    try:
        g_c, y_c = _l5_capture(cand)
        g_i, _y_i = _l5_capture(inc)
        okp, why_p = _l5_poison(g_c, y_c, judge)
        if not okp:
            print(f"LABB5 {name} FAIL poison {why_p}", flush=True)
            return None
        ti, tc, worse, lo, hi = _l5_paired(g_i, g_c, flush, reps)
    except Exception as e:  # noqa: BLE001
        print(f"LABB5 {name} FAIL time {type(e).__name__}: {str(e)[:140]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            print(f"LABB5 {name} device dead", flush=True)
            return "dead"
        return None
    finally:
        del g_c, g_i
    nb_, rbw_, d, _mb = _L5_B5_SPEC[var]
    geo = f"v{var} WK8 BN{rbw_ * 16} MT{nb_ * 8} D{d} S{s}"
    pct = 100.0 * (1.0 - worse)
    print(f"LABB5 {name} {tc:.2f} {worse:.4f} ci=[{lo:.4f},{hi:.4f}] inc={ti:.2f} {geo} {inc_name}",
          flush=True)
    if worse <= _L5_KEEP:
        print(f"LABWIN B5 router {m} {pct:.2f} {name} {geo} ratio={worse:.4f} ci=[{lo:.4f},{hi:.4f}]",
              flush=True)
        return (worse, "router", m, var, s, ev, geo, lo, hi)
    return None


def _l5_note(best, layer, m):
    hit = best.get((layer, m))
    if not hit:
        return f"{layer[:3]}{m}=none"
    return f"{layer[:3]}{m}={hit[0]:.4f}({hit[6].split()[0]})"


def _l5_lab(state, weights, t_start):
    lim = _l5_lim()
    stop = lim["stop"]
    print(f"[lab5] reps={lim['reps']} e1={len(lim['e1'])} b5={len(lim['b5'])} "
          f"elapsed={time.time() - t_start:.1f}s stop={stop:.0f}", flush=True)
    if time.time() - t_start > stop:
        print(f"LABSTOP before build elapsed={time.time() - t_start:.1f}s", flush=True)
        print("LABDONE", flush=True)
        return
    e1 = _l5_e1_mod()
    b5 = _l5_b5_mod()
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    best = {}
    dead = False
    packs = {}
    if e1 is not None:
        for job in lim["e1"]:
            if time.time() - t_start > stop:
                print(f"LABSTOP elapsed={time.time() - t_start:.1f}s before {job[0]}", flush=True)
                break
            got = _l5_e1_job(e1, weights, state, flush, lim["reps"], job, packs, t_start)
            if got == "dead":
                dead = True
                break
            if got:
                key = (got[1], got[2])
                if key not in best or got[0] < best[key][0]:
                    best[key] = got
    if b5 is not None and not dead and time.time() - t_start <= stop:
        blob = _l5_encode_router(weights["router"])
        if blob is None:
            print("LABB5 FAIL encode", flush=True)
        else:
            print(f"LABB5 pack q={blob['q']} exc={blob['nexc']} bytes={blob['planes'].numel()} "
                  f"maxchunk={int(blob['count'].max())}", flush=True)
            for job in lim["b5"]:
                if time.time() - t_start > stop:
                    print(f"LABSTOP elapsed={time.time() - t_start:.1f}s before {job[0]}", flush=True)
                    break
                got = _l5_b5_job(b5, weights, state, flush, lim["reps"], blob, job)
                if got == "dead":
                    break
                if got:
                    key = (got[1], got[2])
                    if key not in best or got[0] < best[key][0]:
                        best[key] = got
    bits = [
        _l5_note(best, "o", 1), _l5_note(best, "o", 8), _l5_note(best, "o", 16), _l5_note(best, "o", 32),
        _l5_note(best, "qkv_gate", 32), _l5_note(best, "unpooler", 1), _l5_note(best, "unpooler", 8),
        _l5_note(best, "router", 1), _l5_note(best, "router", 8), _l5_note(best, "router", 16),
        _l5_note(best, "router", 32),
    ]
    print("LABSUM " + " ".join(bits), flush=True)
    print(f"[lab5] elapsed_prepare={time.time() - t_start:.1f}s", flush=True)
    print("LABDONE", flush=True)
    del flush


_post_prepare_l5_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_l5_base(state, weights, t_start)
    try:
        _l5_lab(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lab5] FAILED {type(e).__name__}: {str(e)[:240]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        print("LABDONE", flush=True)
