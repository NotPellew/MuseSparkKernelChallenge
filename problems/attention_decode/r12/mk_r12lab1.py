"""Round 12 lab CHECK file 1 (never submit): <base> (cand_r11_frozen_b.py, unchanged) + an appended import-time lab
(sm_90 only unless called by a local test) that builds the small-shape TIME BUDGET of the base's routes and A/Bs a few
cheap variants, judge-like (each variant captured ONCE as a CUDA graph; every replay: fresh inputs written into the
captured tensors, a 512 MB read before it (cold L2), rotated order, reference-checked (FP32 torch attention with the
same E4M3 queries, the new rows as stored; the longest request + a rotating one) and compared bitwise to the route).

Budget modes per route (route only; same captured graph):
  cold      flush -> replay(A)                           (= the judge's condition)
  codewarm  flush -> replay(B) -> replay(A), time A only (B = the same route on a second, independent data set with
            its own caches: A's data is cold, its CODE is warm in L2 / the SMs' instruction caches)
  warm      replay(A) -> replay(A), time the second      (data and code warm)
  triv      one tiny fill kernel node, cold and warm      (graph/launch reference)
  cold - codewarm = instruction-fetch cost; codewarm - warm = cold-data latency; warm - triv = the kernels' own
  latency chain (+ the per-extra-node launch cost).
In-kernel phases: SL routes again with -DSL_PROF (12 globaltimer stamps of thread 0 per CTA: start, seq, kvissue,
newkv, qnorm, kvland, tiles, part, cbar1, merge, store, exit), in all three modes; WV9 routes with VAR 8 (PROF: clock64
per role + globaltimer CTA start / consumer end).
Variants: SL configs (push / cluster size / 80-reg cap / clusters per request), WV9 NOFC (VAR 4, the consumer fence
after the full wait: DIAGNOSTIC of its cost at BN64; not shippable until the review of its proof), node splits
(pre-kernel alone, pre + main kernel without merge: diagnostics, outputs not checked).
usage: python r12/mk_r12lab1.py <base.py> <out.py>
"""
import hashlib
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_LAB12" not in base and "_R11_UP" in base and "SL_PROF" in base

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-12 attention lab 1 -- small-shape time budget
# Everything above is cand_r11_frozen_b.py, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
_L12_WV9_OLD = """#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 1, 32) \\
  X(64, 6, 2, 1, 14848) \\
  X(128, 4, 2, 0, 4864) \\
  X(128, 4, 2, 1, 15136)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(64, 3, 2, 1, 32) \\
  X(64, 3, 2, 1, 14848) \\
  X(128, 1, 2, 0, 4864) \\
  X(64, 3, 2, 1, 15136)
#endif
"""
_L12_WV9_NEW = """#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 14852) \\
  X(64, 6, 2, 1, 14856) \\
  X(128, 4, 2, 1, 15140)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 14852) \\
  X(64, 3, 2, 1, 14856) \\
  X(64, 3, 2, 1, 15140)
#endif
"""


def _l12_sources():
    assert _WV9_CU.count(_L12_WV9_OLD) == 1, "WV9 config block not found"
    w = _WV9_CU.replace(_L12_WV9_OLD, _L12_WV9_NEW)
    w = (w.replace("namespace wv9 {", "namespace wv9x {").replace("}  // namespace wv9", "}  // namespace wv9x")
         .replace("wv9::", "wv9x::").replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs")
         .replace("wv9_go", "wv9x_go"))
    s = "#define SL_PROF 1\n" + _SL_CU
    s = (s.replace("namespace sl {", "namespace slp {").replace("}  // namespace sl\n", "}  // namespace slp\n")
         .replace("sl::", "slp::").replace("void sl_launch(", "void slp_launch(")
         .replace("int64_t sl_clusters(", "int64_t slp_clusters(").replace("void sl_prof_set(", "void slp_prof_set(")
         .replace("g_sl_prof", "g_slp_prof"))
    # the WV9 source keeps its own WDEV / WNEG_INF; SL's DEVI / NEG_INF / STAMP stay local to it (SL comes second)
    decl = (_WV9_DECL.replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs") + "\n"
            + _SL_DECL.replace("void sl_launch(", "void slp_launch(").replace("int64_t sl_clusters(", "int64_t slp_clusters(")
            + "\nvoid slp_prof_set(at::Tensor buf);")
    return w + "\n" + s, decl


_L12 = {"mod": None, "err": None}
import hashlib  # noqa: E402


def _l12_module():
    if _L12["mod"] is None and _L12["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            cu, decl = _l12_sources()
            arch, flags = _m_flags()
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _L12["mod"] = load_inline(name=f"ad_l12_{tag}", cpp_sources=decl, cuda_sources=cu,
                                      functions=["wv9x_launch", "wv9x_cfgs", "slp_launch", "slp_prof_set"],
                                      extra_cuda_cflags=flags, verbose=False)
            _L12["cfgs"] = set(int(x) for x in _L12["mod"].wv9x_cfgs())
            print(f"LAB12 module built in {time.time() - t0:.1f}s ({len(_L12['cfgs'])} WV9 configs + SL_PROF)", flush=True)
        except Exception as e:  # noqa: BLE001
            _L12["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            print(f"LAB12 module build failed: {_L12['err']}", flush=True)
    return _L12["mod"]


def _l12_run_slp(data, sc, prof):
    """_run_sl on the SL_PROF build: same geometry (board module), stamps into prof [CTAs][16] (bound at capture)."""
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1],
                                               sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,
                                               sc[4] if len(sc) > 4 else 0)
    invf = _inv_freq(_dev_state(dev), cfg["rope_theta"], dev)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    m = _L12["mod"]
    m.slp_prof_set(prof)
    m.slp_launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                 data["v_scale"], invf, out, batch, length, qkv.stride(1), pt.stride(0), page,
                 window if window else 1 << 30, ns, smem, qs_off, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
                 RMS_EPS, nw, ws, wsl, ncl, push)
    m.slp_prof_set(torch.empty(0, dtype=torch.int64, device=dev))
    return out


def _l12_run_w(data, wc, mod, prof=None, nomerge=False):
    """_run_wv9 on module mod (lab or board) with config wc[1] as given (no _r11_up), dedicated prof buffer;
    nomerge: the main kernel alone (diagnostic)."""
    ns, c = wc[0], wc[1]
    cfg = data["config"]
    mt = (not nomerge and len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and cfg["batch"] <= 32) or (not (c[4] & 32) and ns <= 16)))
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_r(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    launch = mod.wv9x_launch if mod is _L12["mod"] else mod.wv9_launch
    launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv, data["k_scale"],
           data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns, qkv.stride(1),
           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c), cfg["window"],
           _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])),
           prof if prof is not None else ws, int(mt or nomerge))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


def _l12_lengths(gen, batch, ctx, spread, dev):
    if spread == "fixed":
        return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    u = torch.rand((batch,), generator=gen, device=dev)
    return (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))


def _l12_meta(gen, batch, ctx, length, spread, page, dev, max_pages):
    seq = _l12_lengths(gen, batch, ctx, spread, dev)
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    ppr = (seq + length + page - 1) // page
    off = (torch.cumsum(ppr, 0) - ppr)[:, None]
    idx = torch.arange(max_pages, device=dev)[None, :]
    pt = torch.where(idx < ppr[:, None], perm[(off + idx).clamp(max=total - 1)], torch.full_like(perm[:1], -1))
    pos = seq[:, None] + torch.arange(length, device=dev)
    loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    qkv = torch.randn((batch, length, 2304), generator=gen, device=dev)  # q 1024 | k 128 | v 128 | gate 1024
    qkv[..., :1152] *= 2
    return seq, pt.to(torch.int32), pos.reshape(-1), loc, (seq + length).to(torch.int32), qkv.to(torch.bfloat16)


def _l12_data(batch, ctx, length, spread, page, kvs, dev, seed, sliding):
    gen = torch.Generator(device=dev).manual_seed(seed)
    longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
    max_pages = (longest + length + page - 1) // page
    total = batch * max_pages
    seq, pt, pos, loc, csl, qkv = _l12_meta(gen, batch, ctx, length, spread, page, dev, max_pages)
    u = torch.randn((2, 64), generator=gen, device=dev)
    u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
    lo_, hi_ = (0.3, 0.75) if sliding else (0.5, 0.62)
    c2 = lo_ + (hi_ - lo_) * torch.rand((2, 1), generator=gen, device=dev)
    caches = []
    for keys in (True, False):
        c = torch.empty((total, page, 2, 64), dtype=FP8, device=dev)
        flat = c.view(-1, 2, 64)
        for at in range(0, flat.shape[0], 1 << 20):
            n = min(1 << 20, flat.shape[0] - at)
            x = torch.randn((n, 2, 64), generator=gen, device=dev)
            if keys:
                x = c2.sqrt() * u + (1 - c2).sqrt() * x
            flat[at:at + n] = (x / kvs).to(FP8)
        caches.append(c)
    sc = torch.full((), kvs, dtype=torch.float32, device=dev)
    data = {"qkv": qkv, "positions": pos, "cache_loc": loc, "cache_seqlens": csl,
            "cu_seqlens_q": torch.arange(0, batch * length + 1, length, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": caches[0], "v_cache": caches[1], "k_scale": sc,
            "v_scale": sc.clone(), "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": length, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                       "page_size": page, "window": 2048 if sliding else 0,
                       "rope_theta": 500000.0 if sliding else 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": kvs}}
    return data, gen, max_pages


def _l12_refresh(data, gen, ctx, spread, max_pages):
    cfg = data["config"]
    seq, pt, pos, loc, csl, qkv = _l12_meta(gen, cfg["batch"], ctx, cfg["q_len"], spread, cfg["page_size"],
                                            data["qkv"].device, max_pages)
    data["seq_lens"].copy_(seq.to(torch.int32))
    data["page_table"].copy_(pt)
    data["positions"].copy_(pos)
    data["cache_loc"].copy_(loc)
    data["cache_seqlens"].copy_(csl)
    data["qkv"].copy_(qkv)


def _l12_ref(data, bs):
    cfg = data["config"]
    length, hq, hkv, page = cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    ksc, vsc = float(data["k_scale"]), float(data["v_scale"])
    kf = data["k_cache"].view(-1, hkv, 64)
    vf = data["v_cache"].view(-1, hkv, 64)
    refs, kerrs = {}, []
    for b in bs:
        x = data["qkv"][b]
        q = _rms_t(x[:, :hq * 64].reshape(length, hq, 64))
        k = _rms_t(x[:, hq * 64:(hq + hkv) * 64].reshape(length, hkv, 64))
        seq = int(data["seq_lens"][b])
        pos = seq + torch.arange(length, device=x.device)
        if cfg["rope_theta"]:
            q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
        q = q.to(FP8).float() * cfg["qk_scale_factor"]
        loc = data["cache_loc"][b * length:(b + 1) * length]
        k_st = kf[loc].float() * ksc
        kerrs.append(float((k_st - (k / ksc).to(FP8).float() * ksc).norm() / k.norm()))
        t = torch.arange(seq + length, device=x.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = kf[rows].float() * ksc
        vals = vf[rows].float() * vsc
        o = torch.empty((length, hq, 64), device=x.device)
        for j in range(length):
            p = seq + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[j].view(hkv, hq // hkv, 64), keys[lo:p + 1]) * cfg["sm_scale"]
            o[j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
        refs[b] = _rms_t(o) * torch.sigmoid(x[:, (hq + 2 * hkv) * 64:].float()).view(length, hq, 64)
    return refs, max(kerrs)


def _l12_err(out, refs):
    L = next(iter(refs.values())).shape[0]
    return max(float((out[b].float().view(L, 16, 64) - r).norm() / r.norm()) for b, r in refs.items())


def _l12_capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn()
    torch.cuda.synchronize()
    return g, o


# (tag, batch, ctx, q_len, spread, sliding, reps, variants); variant = (name, kind, arg): kind "sl" = SL config arg;
# "slp" = the route's SL config on the SL_PROF build; "w" = the route's WV9 config | arg (VAR bits) on the lab module;
# "wnm" = the route's WV9 config without merge (board module, diagnostic); "pre" = the pre-kernel alone (diagnostic)
_L12_SHAPES = [
    ("sd1", 1, 80000, 1, "fixed", True, 120,
     [("push", "sl", (16, 0, 8, 1, 1)), ("n8", "sl", (8, 0)), ("n12", "sl", (12, 0)), ("m3", "sl", (16, 0, 3)),
      ("PROF", "slp", None)]),
    ("fd1", 1, 80000, 1, "fixed", False, 100,
     [("push", "sl", (2, 0, 8, 132, 1)), ("n4c66", "sl", (4, 0, 8, 66)), ("n8c33", "sl", (8, 0, 8, 33)),
      ("n2c96", "sl", (2, 0, 8, 96)), ("PROF", "slp", None)]),
    ("sv1", 1, 80000, 8, "fixed", True, 100, []),
    ("sv16", 16, 80000, 8, "agentic", True, 100,
     [("NOFC", "w", 4), ("PROF", "w", 8), ("nomerge", "wnm", None), ("pre", "pre", None)]),
    ("fv1", 1, 80000, 8, "fixed", False, 100,
     [("NOFC", "w", 4), ("PROF", "w", 8), ("nomerge", "wnm", None), ("pre", "pre", None)]),
    ("sd16", 16, 80000, 1, "agentic", True, 100, [("nopush", "sl", (6, 0)), ("PROF", "slp", None)]),
    ("sd32", 32, 80000, 1, "agentic", True, 100, [("nopush", "sl", (7, 0)), ("PROF", "slp", None)]),
    ("sv32", 32, 80000, 8, "agentic", True, 100,
     [("NOFC", "w", 4), ("PROF", "w", 8), ("nomerge", "wnm", None), ("pre", "pre", None)]),
    ("fv16", 16, 80000, 8, "agentic", False, 40, [("NOFC", "w", 4)]),
]
_L12_SLP = ["start", "seq", "kvissue", "newkv", "qnorm", "kvland", "tiles", "part", "cbar1", "merge", "store", "exit"]
_L12_DEADLINE = 262.0  # s after import start (the judge's prepare limit is 300 s)


def _l12_route_wc(route, data):
    """The WV9 route (ns, config, ...) with the r11 upgrade applied, as _run_wv9 runs it."""
    return (route[1][0], _r11_up(route[1][1], data)) + tuple(route[1][2:])


def _l12_fns(data, route, var, dev, nctas):
    """[(name, fn, checked, prof buffer or None, kind)] for the route + variants on data."""
    out = [("route", lambda: kernel_fn(data), True, None, "route")]
    for name, kind, arg in var:
        if kind == "sl":
            if route[0] != "sl" or not _sl_usable(data["config"], data["page_table"].shape, arg):
                continue
            out.append((name, (lambda a=arg: _run_sl(data, a)), True, None, kind))
        elif kind == "slp":
            if route[0] != "sl" or _L12["mod"] is None:
                continue
            pb = torch.zeros((nctas * 16,), dtype=torch.int64, device=dev)
            out.append((name, (lambda pb=pb: _l12_run_slp(data, route[1], pb)), True, pb, kind))
        elif kind == "w":
            if route[0] != "wv9" or _L12["mod"] is None:
                continue
            wc = _l12_route_wc(route, data)
            c = wc[1][:4] + (wc[1][4] | arg,)
            if _cid9(c) not in _L12["cfgs"]:
                print(f"LAB12 {name}: config {c} not compiled", flush=True)
                continue
            wc2 = (wc[0], c) + tuple(wc[2:])
            pb = torch.zeros((max(1, data["config"]["batch"]) * wc[0] * 16,), dtype=torch.int64, device=dev) if arg & 8 else None
            out.append((name, (lambda wc2=wc2, pb=pb: _l12_run_w(data, wc2, _L12["mod"], pb)), True, pb, kind))
        elif kind == "wnm":
            if route[0] != "wv9":
                continue
            wc = _l12_route_wc(route, data)
            out.append((name, (lambda wc=wc: _l12_run_w(data, wc, _WV9["mod"], None, True)), False, None, kind))
        elif kind == "pre":
            if route[0] != "wv9":
                continue
            out.append((name, (lambda: _pre_r(data)), False, None, kind))
    return out


def _l12_slp_read(pb, ncta):
    """min / max over CTAs of each stamp, us relative to the earliest start; None if any CTA did not stamp."""
    v = pb.view(-1, 16)[:ncta, :12].cpu()
    if bool((v[:, 0] == 0).any()) or bool((v[:, 11] == 0).any()):
        return None
    t0 = int(v[:, 0].min())
    d = (v - t0).double() / 1e3
    return [(float(d[:, i].min()), float(d[:, i].max())) for i in range(12)]


def _l12_wp_read(pb, ncta):
    """WV9 PROF: median over CTAs of the clock64 slots 0..11 (cycles) + span (us) from the earliest CTA start to the
    last consumer end, and the median CTA's own start->consumer-end."""
    v = pb.view(-1, 16)[:ncta].cpu()
    if bool((v[:, 12] == 0).any()):
        return None
    med = v[:, :12].median(0).values.tolist()
    span = float(v[:, 13].max() - v[:, 12].min()) / 1e3
    own = float((v[:, 13] - v[:, 12]).median()) / 1e3
    st = float(v[:, 12].max() - v[:, 12].min()) / 1e3
    return med, span, own, st


def _l12_med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def _lab12(only=None, deadline=_L12_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    _l12_module()
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    triv = torch.zeros(1024, dtype=torch.float32, device=dev)
    gt, _ = _l12_capture(lambda: triv.fill_(1.0))
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, reps, var) in enumerate(_L12_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 25:
            print(f"LAB12 skip {tag}: prepare budget", flush=True)
            continue
        try:
            dA, genA, mpA = _l12_data(batch, ctx, length, spread, 1, 1.0, dev, 12000 + si, sliding)
            dB, genB, mpB = _l12_data(batch, ctx, length, spread, 1, 1.0, dev, 12500 + si, sliding)
            cfg = dA["config"]
            route = _choice(cfg, dA["page_table"].shape)
            if route[0] == "sl":
                ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, cfg["window"], dA["page_table"].shape[1],
                                                           *[route[1][i] if len(route[1]) > i else d
                                                             for i, d in enumerate((16, 0, 8, 1, 0))])
                nctas = ns * batch * ncl
            elif route[0] == "wv9":
                nctas = batch * route[1][0]
            else:
                nctas = 1
            fA = _l12_fns(dA, route, var, dev, nctas)
            fB = _l12_fns(dB, route, var, dev, nctas)
            names = [f[0] for f in fA]
            assert names == [f[0] for f in fB]
            gA, oA, gB = [], [], []
            for (n, fn, ck, pb, kd), (_, fnb, _, _, _) in zip(fA, fB):
                g, o = _l12_capture(fn)
                gA.append(g)
                oA.append(o)
                gB.append(_l12_capture(fnb)[0])
            nv = len(fA)
            prof_ix = [i for i in range(nv) if fA[i][3] is not None]
            ts = [[] for _ in range(nv)]
            bad, errs, diff = [0] * nv, [0.0] * nv, [0.0] * nv
            tcw, tw, ttc, ttw = [], [], [], []
            pc = {i: {"cold": [], "codewarm": [], "warm": []} for i in prof_ix}
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l12_refresh(dA, genA, ctx, spread, mpA)
                    _l12_refresh(dB, genB, ctx, spread, mpB)
                torch.cuda.synchronize()
                ev = []
                for k in range(nv):
                    i = (k + r) % nv
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gA[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                    if i in pc:
                        pc[i]["cold"].append(fA[i][3].clone())
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                # correctness (every checked variant, every rep): the longest request + a rotating one
                sl_ = dA["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _l12_ref(dA, bs)
                for i in range(nv):
                    if not fA[i][2]:
                        continue
                    err = _l12_err(oA[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    d = float((oA[i].float() - oA[0].float()).abs().max())
                    diff[i] = max(diff[i], d if d == d else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(oA[i]).all()):
                        bad[i] += 1
                # budget modes on the route (index 0) and on the PROF variants
                for i in [0] + prof_ix:
                    a, m_, e = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                    flush.sum()
                    gB[i].replay()
                    m_.record()
                    gA[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    if i == 0:
                        tcw.append(m_.elapsed_time(e) * 1e3)
                    else:
                        pc[i]["codewarm"].append(fA[i][3].clone())
                    gA[i].replay()
                    torch.cuda.synchronize()
                    a.record()
                    gA[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    if i == 0:
                        tw.append(a.elapsed_time(e) * 1e3)
                    else:
                        pc[i]["warm"].append(fA[i][3].clone())
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                flush.sum()
                a.record()
                gt.replay()
                e.record()
                torch.cuda.synchronize()
                ttc.append(a.elapsed_time(e) * 1e3)
                gt.replay()
                torch.cuda.synchronize()
                a.record()
                gt.replay()
                e.record()
                torch.cuda.synchronize()
                ttw.append(a.elapsed_time(e) * 1e3)
                done += 1
            med = [_l12_med(t) for t in ts]
            parts = []
            for i in range(nv):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(done))
                parts.append(f"{names[i]} {med[i]:.2f} x{rat[len(rat) // 2]:.3f} b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}"
                             + ("" if fA[i][2] else " (diag)"))
                nbad_all += bad[i]
            print(f"LAB12 {tag} [{_fmt(route)}] n{done} | " + " | ".join(parts), flush=True)
            print(f"LAB12 {tag} budget: cold {med[0]:.2f} codewarm {_l12_med(tcw):.2f} warm {_l12_med(tw):.2f} | "
                  f"triv cold {_l12_med(ttc):.2f} warm {_l12_med(ttw):.2f} | icache {med[0] - _l12_med(tcw):.2f} "
                  f"data {_l12_med(tcw) - _l12_med(tw):.2f} chain {_l12_med(tw) - _l12_med(ttw):.2f}", flush=True)
            for i in prof_ix:
                for mode in ("cold", "codewarm", "warm"):
                    bufs = pc[i][mode]
                    if fA[i][4] == "slp":
                        rows = [x for x in (_l12_slp_read(b, nctas) for b in bufs) if x is not None]
                        if not rows:
                            print(f"LAB12 {tag} slprof {mode}: no stamps", flush=True)
                            continue
                        s = " ".join(f"{_L12_SLP[k]}={_l12_med([x[k][0] for x in rows]):.2f}/"
                                     f"{_l12_med([x[k][1] for x in rows]):.2f}" for k in range(12))
                        print(f"LAB12 {tag} slprof {mode} n{len(rows)} | {s}", flush=True)
                    else:
                        rows = [x for x in (_l12_wp_read(b, nctas) for b in bufs) if x is not None]
                        if not rows:
                            print(f"LAB12 {tag} wvprof {mode}: no stamps", flush=True)
                            continue
                        mc = [_l12_med([x[0][k] for x in rows]) for k in range(12)]
                        print(f"LAB12 {tag} wvprof {mode} n{len(rows)} | span {_l12_med([x[1] for x in rows]):.2f} us "
                              f"own {_l12_med([x[2] for x in rows]):.2f} start-skew {_l12_med([x[3] for x in rows]):.2f} | "
                              f"cyc: cwait {mc[0]:.0f} qk {mc[1]:.0f} smx {mc[2]:.0f} pv {mc[3]:.0f} lwait {mc[4]:.0f} "
                              f"liss {mc[5]:.0f} twait {mc[6]:.0f} twork {mc[7]:.0f} tiles {mc[8]:.0f} ctot {mc[9]:.0f} "
                              f"ltot {mc[10]:.0f} ttot {mc[11]:.0f}", flush=True)
            del gA, gB, oA, dA, dB, fA, fB
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12 {tag} failed: {type(e).__name__}: {str(e)[:300]} | "
                  f"{traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB12 done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}",
          flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r12 LAB-1 CHECK FILE (never submit): cand_r11_frozen_b.py + "
                  "import-time small-shape budget lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
