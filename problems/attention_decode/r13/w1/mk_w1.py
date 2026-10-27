"""W1 step 1 (measurement only, no kernel change): full verify v16 / v32 on WV9 TU -- per-role clock64 budget.

Base: cand_r12_frozen_c.py (F-c12, md5 c7ad9960), never edited. The generated file is the base byte-for-byte
plus an appended import-time lab. The lab builds its OWN copy of the WV9 source (_WV9_CU) with two configs only:

  15136 = TS|DS|TR|LD|TM  the board's full-verify TU config (128, 4, 2, 1) -- the paired A/B control
  15144 = 15136 | 8       the same kernel with PROF, the measured one

PROF (VAR 8) records clock64 phase sums per role into p.prof[CTA][16] (slot comment above wv9_kernel):
  0 cons wait-full, 1 cons QK (issue+wait), 2 cons softmax+pack, 3 cons PV (issue+wait),
  4 loader wait-empty, 5 loader issue, 6 transposer wait-landed, 7 transposer work,
  8 tiles, 9 cons total, 10 loader total, 11 transposer total, 12 CTA start (globaltimer ns), 13 cons end.
Read out as the r12 lab1 tail did (r12/mk_r12lab1.py, _l12_wp_read / "LAB12 <tag> wvprof" lines) and the r9 PROF
lines (NOTES "R9-1 RESULT": consumers wait/QK/softmax/PV, loader wait/issue, transposer wait/work per tile).

Route at both shapes (scored indices 9 / 11): _TABLE[(False, 16|32, 8, 16, 2, 1)] = ('wv9', (132, (128, 4, 2, 1, 32),
't')), upgraded by _r11_up to VAR 15136, followed by merge_tu (_MT_CU). No PW: _R12_PW only carries 14848.

Prints, per shape: the cold graph time (route / prof / nomerge) and
  W1 <tag> role cyc/tile  ...   the per-tile budget of the three roles (the W1 decision input)
  W1 <tag> role raw cyc   ...   the per-CTA median sums (comparable to the r9 PROF numbers)
  W1 <tag> span / own / skew / tiles distribution
  W1 <tag> us/tile @1.98GHz + busy% + binder (the role with the largest active cycles per tile)

usage:
  python r13/w1/mk_w1.py <base.py> <out.py>
"""
import hashlib
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_W1" not in base and "_R11_UP" in base and "15136" in base
assert base.splitlines()[0] == "# okc: problem=muse_attention_decode", base.splitlines()[0]

tail = r'''

# ======== appended (LAB ONLY, never submit): r13 W1 -- WV9 TU full-verify role budget (VAR 15144 = 15136 | PROF)
# Everything above is cand_r12_frozen_c.py (md5 c7ad9960), unchanged; nothing here is used by kernel_fn. The lab
# builds its own WV9 source with two configs (15136 route control, 15144 = +PROF) under namespace wv9x, so the
# board's module and SASS are untouched.
import hashlib  # noqa: E402
import os  # noqa: E402

_W1_WV9_OLD = """#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 31232) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 1, 32) \\
  X(64, 6, 2, 1, 14848) \\
  X(128, 4, 2, 0, 4864) \\
  X(128, 4, 2, 1, 15136)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 31232) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(64, 3, 2, 1, 32) \\
  X(64, 3, 2, 1, 14848) \\
  X(128, 1, 2, 0, 4864) \\
  X(64, 3, 2, 1, 15136)
#endif
"""
_W1_WV9_NEW = """#define WV9_CFGS(X) \\
  X(128, 4, 2, 1, 15136) \\
  X(128, 4, 2, 1, 15144)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 15136) \\
  X(64, 3, 2, 1, 15144)
#endif
"""
_W1_ROUTE = (132, (128, 4, 2, 1, 32), "t")  # _TABLE full verify B16/B32; _r11_up -> VAR 15136; merge_tu
_W1_PROF_VAR = 15144                        # 15136 | 8 (PROF)
_W1_SHAPES = [  # tag, batch, ctx, q_len, spread, sliding, reps
    ("fv16", 16, 80000, 8, "agentic", False, 12),  # scored index 9
    ("fv32", 32, 80000, 8, "agentic", False, 12),  # scored index 11
]
_W1_SLOTS = ("cwait", "qk", "smx", "pv", "lwait", "liss", "twait", "twork", "tiles", "ctot", "ltot", "ttot")
_W1_DEADLINE = float(os.environ.get("W1_DEADLINE", "262.0"))  # s after import start (judge prepare limit 300 s)
_W1 = {"mod": None, "err": None, "cfgs": set()}


def _w1_sources():
    assert _WV9_CU.count(_W1_WV9_OLD) == 1, "WV9 config block not found"
    w = _WV9_CU.replace(_W1_WV9_OLD, _W1_WV9_NEW)
    w = (w.replace("namespace wv9 {", "namespace wv9x {").replace("}  // namespace wv9", "}  // namespace wv9x")
         .replace("wv9::", "wv9x::").replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs")
         .replace("wv9_go", "wv9x_go"))
    decl = _WV9_DECL.replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs")
    return w, decl


def _w1_module():
    if _W1["mod"] is None and _W1["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            cu, decl = _w1_sources()
            arch, flags = _m_flags()
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _W1["mod"] = load_inline(name=f"ad_w1_{tag}", cpp_sources=decl, cuda_sources=cu,
                                     functions=["wv9x_launch", "wv9x_cfgs"], extra_cuda_cflags=flags, verbose=False)
            _W1["cfgs"] = set(int(x) for x in _W1["mod"].wv9x_cfgs())
            print(f"W1 lab module built in {time.time() - t0:.1f}s ({len(_W1['cfgs'])} WV9 configs)", flush=True)
        except Exception as e:  # noqa: BLE001
            _W1["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            print(f"W1 lab module build failed: {_W1['err']}", flush=True)
    return _W1["mod"]


def _w1_run_w(data, wc, prof=None, nomerge=False):
    """_run_wv9 on the lab module with config wc[1] as given (no _r11_up, no PW), dedicated prof buffer."""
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
    _W1["mod"].wv9x_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                           qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                           cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                           int(bool(cfg["rope_theta"])), prof if prof is not None else ws, int(mt or nomerge))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


# --- synthetic inputs, shaped like the scored cases (same helpers as r12/mk_r12lab1.py) ---------------------------
def _w1_lengths(gen, batch, ctx, spread, dev):
    if spread == "fixed":
        return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    u = torch.rand((batch,), generator=gen, device=dev)
    return (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))


def _w1_meta(gen, batch, ctx, length, spread, page, dev, max_pages):
    seq = _w1_lengths(gen, batch, ctx, spread, dev)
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


def _w1_data(batch, ctx, length, spread, page, kvs, dev, seed, sliding):
    gen = torch.Generator(device=dev).manual_seed(seed)
    longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
    max_pages = (longest + length + page - 1) // page
    total = batch * max_pages
    seq, pt, pos, loc, csl, qkv = _w1_meta(gen, batch, ctx, length, spread, page, dev, max_pages)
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


def _w1_refresh(data, gen, ctx, spread, max_pages):
    cfg = data["config"]
    seq, pt, pos, loc, csl, qkv = _w1_meta(gen, cfg["batch"], ctx, cfg["q_len"], spread, cfg["page_size"],
                                           data["qkv"].device, max_pages)
    data["seq_lens"].copy_(seq.to(torch.int32))
    data["page_table"].copy_(pt)
    data["positions"].copy_(pos)
    data["cache_loc"].copy_(loc)
    data["cache_seqlens"].copy_(csl)
    data["qkv"].copy_(qkv)


def _w1_ref(data, bs):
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


def _w1_err(out, refs):
    L = next(iter(refs.values())).shape[0]
    return max(float((out[b].float().view(L, 16, 64) - r).norm() / r.norm()) for b, r in refs.items())


def _w1_capture(fn):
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


def _w1_read(pb, ncta):
    """PROF readout: per-CTA medians of the 12 clock64 slots, per-tile rates over the CTAs that did work, span from
    the earliest CTA start to the last consumer end (us), the median CTA's own start->consumer-end, start skew."""
    v = pb.view(-1, 16)[:ncta].cpu().double()
    started = v[:, 12] != 0
    tiles = v[:, 8]
    live = started & (tiles > 0)
    if not bool(started.any()) or not bool(live.any()):
        return None
    vv, tt = v[live], tiles[live].clamp(min=1.0)
    out = {"ctas": float(started.sum()), "ncta": float(ncta), "empty": float((started & (tiles <= 0)).sum())}
    for i, n in enumerate(_W1_SLOTS[:8]):
        out[n] = float(vv[:, i].median())
        out[n + "_t"] = float((vv[:, i] / tt).median())
    for n, i in (("tiles", 8), ("ctot", 9), ("ltot", 10), ("ttot", 11)):
        out[n] = float(vv[:, i].median())
    out["ctot_t"] = float((vv[:, 9] / tt).median())
    out["ltot_t"] = float((vv[:, 10] / tt).median())
    out["ttot_t"] = float((vv[:, 11] / tt).median())
    ts = v[started, 12]
    out["span"] = float(vv[:, 13].max() - ts.min()) / 1e3
    out["own"] = float((vv[:, 13] - vv[:, 12]).median()) / 1e3
    out["skew"] = float(ts.max() - ts.min()) / 1e3
    tl = tiles[live]
    out["tiles_p10"] = float(tl.quantile(0.1))
    out["tiles_p90"] = float(tl.quantile(0.9))
    out["tiles_max"] = float(tl.max())
    return out


def _w1_med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")


def _lab_w1(only=None, reps_scale=1.0, deadline=None, reps_override=None):
    t0 = time.time()
    deadline = _W1_DEADLINE if deadline is None else deadline
    dev = torch.device("cuda", torch.cuda.current_device())
    if _w1_module() is None:
        print("W1 lab module unavailable: " + str(_W1["err"]), flush=True)
        return
    print(f"W1 start {time.strftime('%H:%M:%S')} gpu {torch.cuda.get_device_name(0)} "
          f"sm_{''.join(str(x) for x in torch.cuda.get_device_capability())} cfgs {sorted(_W1['cfgs'])} "
          f"deadline {deadline:.0f}s", flush=True)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, base_reps) in enumerate(_W1_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = int(reps_override) if reps_override else max(4, int(base_reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 30:
            print(f"W1 skip {tag}: prepare budget ({time.time() - _IMPORT_T0:.0f}s)", flush=True)
            continue
        try:
            d, gen, mp = _w1_data(batch, ctx, length, spread, 1, 1.0, dev, 12000 + si, sliding)
            cfg = d["config"]
            route = _choice(cfg, d["page_table"].shape)
            okr = route[0] == "wv9" and tuple(route[1]) == _W1_ROUTE
            print(f"W1 {tag} route {_fmt(route)} expected wv9 {_W1_ROUTE} -> {okr} | "
                  f"prof cfg {_cid9((128, 4, 2, 1, _W1_PROF_VAR))} compiled "
                  f"{_cid9((128, 4, 2, 1, _W1_PROF_VAR)) in _W1['cfgs']}", flush=True)
            ncta = _W1_ROUTE[0] if (_W1_ROUTE[1][4] & 32) else batch * _W1_ROUTE[0]  # TU: nsplit = CTAs in total
            pbp = torch.zeros((batch * _W1_ROUTE[0] * 16,), dtype=torch.int64, device=dev)
            pbn = torch.zeros((batch * _W1_ROUTE[0] * 16,), dtype=torch.int64, device=dev)
            # (name, fn, reference-checked, prof buffer, collect stamps)
            fns = [("route", lambda d=d: _run_wv9(d, _W1_ROUTE), True, None, False),
                   ("prof", lambda d=d, pb=pbp: _w1_run_w(d, (132, (128, 4, 2, 1, _W1_PROF_VAR), "t"), pb), True,
                    pbp, True),
                   ("nomerge", lambda d=d, pb=pbn: _w1_run_w(d, (132, (128, 4, 2, 1, _W1_PROF_VAR), "t"), pb, True),
                    False, pbn, False)]
            gs, outs = [], []
            for (n, fn, ck, pb, want) in fns:
                g, o = _w1_capture(fn)
                gs.append(g)
                outs.append(o)
            nv = len(fns)
            ts = [[] for _ in range(nv)]
            bad, errs, diffs = [0] * nv, [0.0] * nv, [0.0] * nv
            pbufs = []
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _w1_refresh(d, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(nv):
                    i = (k + r) % nv
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                    if fns[i][4]:
                        pbufs.append(fns[i][3].clone())
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                sl_ = d["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _w1_ref(d, bs)
                for i in range(nv):
                    if not fns[i][2]:
                        continue
                    err = _w1_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    dd = float((outs[i].float() - outs[0].float()).abs().max())
                    diffs[i] = max(diffs[i], dd if dd == dd else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                done += 1
            med = [_w1_med(t) for t in ts]
            ratio = _w1_med(sorted(ts[0][r] / ts[1][r] for r in range(done)))
            nbad_all += bad[1]
            print(f"W1 {tag} graph cold us n{done} | route {med[0]:.2f} | prof {med[1]:.2f} x{ratio:.3f} "
                  f"b{bad[1]} e{errs[1]:.4f} d{diffs[1]:.1e} | nomerge {med[2]:.2f} | merge_tu+1 node "
                  f"{med[1] - med[2]:.2f}", flush=True)
            rows = [x for x in (_w1_read(pb, ncta) for pb in pbufs) if x is not None]
            if not rows:
                print(f"W1 {tag} prof: no stamps", flush=True)
            else:
                mc = {k: _w1_med([x[k] for x in rows]) for k in rows[0]}
                act = mc["qk_t"] + mc["smx_t"] + mc["pv_t"]
                rates = {"cons": act, "loader": mc["liss_t"], "transposer": mc["twork_t"]}
                binder = max(rates, key=rates.get)
                print(f"W1 {tag} role cyc/tile n{len(rows)} | cons wait {mc['cwait_t']:.0f} qk {mc['qk_t']:.0f} "
                      f"smx {mc['smx_t']:.0f} pv {mc['pv_t']:.0f} act {act:.0f} tot {mc['ctot_t']:.0f} | "
                      f"load wait {mc['lwait_t']:.0f} iss {mc['liss_t']:.0f} tot {mc['ltot_t']:.0f} | "
                      f"tr wait {mc['twait_t']:.0f} work {mc['twork_t']:.0f} tot {mc['ttot_t']:.0f}", flush=True)
                print(f"W1 {tag} role raw cyc | cwait {mc['cwait']:.0f} qk {mc['qk']:.0f} smx {mc['smx']:.0f} "
                      f"pv {mc['pv']:.0f} lwait {mc['lwait']:.0f} liss {mc['liss']:.0f} twait {mc['twait']:.0f} "
                      f"twork {mc['twork']:.0f} | tiles {mc['tiles']:.0f} ctot {mc['ctot']:.0f} "
                      f"ltot {mc['ltot']:.0f} ttot {mc['ttot']:.0f}", flush=True)
                print(f"W1 {tag} ctas {mc['ctas']:.0f}/{mc['ncta']:.0f} empty {mc['empty']:.0f} | span "
                      f"{mc['span']:.2f} us own {mc['own']:.2f} skew {mc['skew']:.2f} | tiles p10 "
                      f"{mc['tiles_p10']:.0f} p90 {mc['tiles_p90']:.0f} max {mc['tiles_max']:.0f}", flush=True)
                print(f"W1 {tag} us/tile@1.98GHz | cons act {act / 1980:.3f} | load iss {mc['liss_t'] / 1980:.3f} | "
                      f"tr work {mc['twork_t'] / 1980:.3f} | span/tile {mc['span'] * 1980 / max(mc['tiles'], 1):.0f} "
                      f"cyc | busy% cons {100 * act / max(mc['ctot_t'], 1):.0f} "
                      f"load {100 * mc['liss_t'] / max(mc['ltot_t'], 1):.0f} "
                      f"tr {100 * mc['twork_t'] / max(mc['ttot_t'], 1):.0f} | binder {binder}", flush=True)
            del gs, outs, pbp, pbn, d
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"W1 {tag} failed: {type(e).__name__}: {str(e)[:300]} | "
                  f"{traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"W1 done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}",
          flush=True)


if torch.cuda.is_available() and os.environ.get("W1_NOAUTO", "") != "1":
    try:
        _lab_w1(only=[s for s in os.environ.get("W1_ONLY", "").split(",") if s] or None,
                reps_scale=float(os.environ.get("W1_REPS", "1")),
                deadline=float(os.environ.get("W1_DEADLINE", "262")))
    except Exception as _e:  # noqa: BLE001
        import traceback

        print(f"W1 failed: {type(_e).__name__}: {str(_e)[:300]} | {traceback.format_exc().splitlines()[-3:]}",
              flush=True)
'''
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r13 W1 LAB (never submit): cand_r12_frozen_c.py + "
                  "import-time WV9 TU full-verify PROF lab (VAR 15144 = 15136 | 8)\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
