"""Round 11 lab CHECK file (never submit): <base> (the board cand_r10_frozen_fp.py) + an appended import-time lab
(sm_90 only; inert elsewhere except when a local test calls it): a separate build (_R11, namespace wv9x) of the
round-11 WV9 source (r11/wv9_r11.cu = r11/mk_wv9src.py over the board's _WV9_CU) with consumer variants as VAR bits
(64 DR, 128 LZ, 256 TS, 512 DS, 1024 LZW), timed against the board's own route per shape, paired and judge-like:
each variant captured ONCE as a CUDA graph; every replay gets fresh inputs (lengths, page table, qkv) written into
the captured tensors, a 512 MB read before it (cold L2), rotated order; every replay reference-checked (FP32 torch
attention with the same E4M3 queries; the longest request + a rotating one) and compared bitwise to the board's
output on the same inputs (maxdiff). Keys are the judge's "soft" keys (unit RMS, a shared direction per head with
c2 in [0.5, 0.62] full / [0.3, 0.75] sliding), so the running max behaves as on the scored shapes.
usage: python r11/mk_r11lab.py <base.py> <wv9_r11.cu> <out.py>
"""
import hashlib
import sys

base_p, cu_p, out_p = sys.argv[1:4]
base = open(base_p).read()
cu = open(cu_p).read()
assert "_LAB11" not in base and "merge_tu" in base
# own namespace / host symbols (a separate extension module anyway)
cu = (cu.replace("namespace wv9 {", "namespace wv9x {").replace("}  // namespace wv9", "}  // namespace wv9x")
      .replace("wv9::", "wv9x::").replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs")
      .replace("wv9_go", "wv9x_go"))
assert "'''" not in cu

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-11 attention lab 2 -- WV9 consumer instruction cuts
# Everything above is the board file, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
@@R11_CU@@
_R11_DECL = ("void wv9x_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof, int64_t nomerge);\n"
             "std::vector<int64_t> wv9x_cfgs();")
_R11 = {"mod": None, "err": None}


def _r11_module():
    if _R11["mod"] is None and _R11["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            arch, flags = _m_flags()
            tag = hashlib.sha1((_R11_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _R11["mod"] = load_inline(name=f"ad_r11_{tag}", cpp_sources=_R11_DECL, cuda_sources=_R11_CU,
                                      functions=["wv9x_launch", "wv9x_cfgs"], extra_cuda_cflags=flags, verbose=False)
            _R11["cfgs"] = set(int(x) for x in _R11["mod"].wv9x_cfgs())
            print(f"LAB11 r11 module built in {time.time() - t0:.1f}s ({len(_R11['cfgs'])} configs)", flush=True)
        except Exception as e:  # noqa: BLE001
            _R11["err"] = f"{type(e).__name__}: {str(e)[-400:]}"
            print(f"LAB11 r11 build failed: {_R11['err']}", flush=True)
    return _R11["mod"]


def _run_r11(data, wc):
    """_run_wv9 with the r11 module (same pre-kernel, same merges: merge_tu / merge_t from M2, wv_merge in-module)."""
    ns, c = wc[0], wc[1]
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and data["config"]["batch"] <= 32) or (not (c[4] & 32) and ns <= 16)))
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_r(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _R11["mod"].wv9x_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                            qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                            cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                            int(bool(cfg["rope_theta"])), ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


def _r11_ok(c):
    return _R11["mod"] is not None and _cid9(c) in _R11["cfgs"]


_V11B = [(128, "LZ"), (1024, "W"), (64, "DR"), (256, "TS"), (512, "DS"), (2048, "TR"), (4096, "LD")]


def _v11name(v):
    return "+".join(n for b, n in _V11B if v & b) or "ctl"


_TU_VARS = [0, 768, 2048, 4096, 2816, 4864, 6912, 6656]   # + 32 (TU)
_B64_VARS = [0, 512, 2048, 4096, 6656]
_SYNC_VARS = [0, 4608, 4864]
_SHORT = [0, 768, 6912, 6656]
_LAB11_SHAPES = [  # (tag, batch, ctx, q_len, spread, page, kv_scale, reps, sliding, (ns, (bn, st, nld, mode), merge, tu), vars)
    ("fB16", 16, 80000, 8, "agentic", 1, 1.0, 60, False, (132, (128, 4, 2, 1), "t", 32), _TU_VARS),
    ("fB32", 32, 80000, 8, "agentic", 1, 1.0, 50, False, (132, (128, 4, 2, 1), "t", 32), _TU_VARS),
    ("fB1", 1, 80000, 8, "fixed", 1, 1.0, 50, False, (132, (64, 6, 2, 1), None, 0), _B64_VARS),
    ("sB16", 16, 80000, 8, "agentic", 1, 1.0, 50, True, (8, (64, 6, 2, 1), "t", 0), _B64_VARS),
    ("sB32", 32, 80000, 8, "agentic", 1, 1.0, 50, True, (4, (64, 6, 2, 1), "t", 0), _B64_VARS),
    ("fB40c50", 40, 50000, 8, "agentic", 1, 1.0, 30, False, (3, (128, 4, 2, 0), "t", 0), _SYNC_VARS),
    ("fB36c80", 36, 80000, 8, "agentic", 1, 1.0, 20, False, (3, (128, 4, 2, 0), "t", 0), _SYNC_VARS),
    ("fB40c80", 40, 80000, 8, "agentic", 1, 1.0, 20, False, (3, (128, 4, 2, 0), "t", 0), _SYNC_VARS),
    ("fB4", 4, 80000, 8, "agentic", 1, 1.0, 20, False, (32, (128, 4, 2, 0), None, 0), _SYNC_VARS),
    ("fB24q5", 24, 80000, 5, "agentic", 1, 1.0, 20, False, (132, (128, 4, 2, 1), "t", 32), _SHORT),
    ("fB16p16kv", 16, 60000, 8, "agentic", 16, 0.015625, 20, False, (132, (128, 4, 2, 1), "t", 32), _SHORT),
    ("fB8m", 8, 40000, 8, "mixed", 1, 1.0, 20, False, (132, (128, 4, 2, 1), "t", 32), _SHORT),
    ("fB6c3k", 6, 3000, 8, "agentic", 1, 1.0, 20, False, (132, (128, 4, 2, 1), "t", 32), _SHORT),
    ("sB24p64kv", 24, 80000, 8, "agentic", 64, 0.015625, 20, True, (5, (64, 6, 2, 1), "t", 0), [0, 6656]),
]


def _lab11_lengths(gen, batch, ctx, spread, dev):
    if spread == "fixed":
        return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    if spread == "agentic":
        u = torch.rand((batch,), generator=gen, device=dev)
        return (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
    z = torch.randn((batch,), generator=gen, device=dev)
    return (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()


def _lab11_longest(ctx, spread):
    return ctx if spread == "fixed" else (math.ceil(ctx * 1.075) if spread == "agentic" else 4 * ctx)


def _lab11_meta(gen, batch, ctx, length, spread, page, dev, max_pages):
    seq = _lab11_lengths(gen, batch, ctx, spread, dev)
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    ppr = (seq + length + page - 1) // page
    off = (torch.cumsum(ppr, 0) - ppr)[:, None]
    idx = torch.arange(max_pages, device=dev)[None, :]
    pt = torch.where(idx < ppr[:, None], perm[(off + idx).clamp(max=total - 1)], torch.full_like(perm[:1], -1))
    pos = seq[:, None] + torch.arange(length, device=dev)
    loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    qkv = torch.randn((batch, length, 2304), generator=gen, device=dev)  # q 1024 | k 128 | v 128 | gate 1024
    qkv[..., :1152] *= 2  # q and the new k: 2 x N(0, 1) as the reference
    return seq, pt.to(torch.int32), pos.reshape(-1), loc, (seq + length).to(torch.int32), qkv.to(torch.bfloat16)


def _lab11_data(batch, ctx, length, spread, page, kvs, dev, seed, sliding):
    gen = torch.Generator(device=dev).manual_seed(seed)
    max_pages = (_lab11_longest(ctx, spread) + length + page - 1) // page
    total = batch * max_pages
    seq, pt, pos, loc, csl, qkv = _lab11_meta(gen, batch, ctx, length, spread, page, dev, max_pages)
    # the judge's "soft" keys: k = sqrt(c2) u + sqrt(1 - c2) z per kv head (unit RMS), values N(0, 1)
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


def _lab11_refresh(data, gen, ctx, spread, max_pages):
    cfg = data["config"]
    seq, pt, pos, loc, csl, qkv = _lab11_meta(gen, cfg["batch"], ctx, cfg["q_len"], spread, cfg["page_size"],
                                              data["qkv"].device, max_pages)
    data["seq_lens"].copy_(seq.to(torch.int32))
    data["page_table"].copy_(pt)
    data["positions"].copy_(pos)
    data["cache_loc"].copy_(loc)
    data["cache_seqlens"].copy_(csl)
    data["qkv"].copy_(qkv)


def _lab11_ref(data, bs):
    """FP32 torch attention with the same E4M3 queries over requests bs, attending the new rows as stored; scales
    applied. Returns ({b: ref [L, Hq, 64]}, new-key rel L2)."""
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


def _lab11_err(out, refs):
    L = next(iter(refs.values())).shape[0]
    return max(float((out[b].float().view(L, 16, 64) - r).norm() / r.norm()) for b, r in refs.items())


def _lab11_capture(fn):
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


def _lab11_variants(cfg, pts, route, vars_):
    board = _choice(cfg, pts)
    out = [("board", board, None)]
    ns, (bn, st, nld, mode), mg, tu = route
    for v in vars_:
        c = (bn, st, nld, mode, tu | v)
        wc = (ns, c, mg) if mg else (ns, c)
        if _r11_ok(c):
            out.append((_v11name(v), ("r11", wc), wc))
    return out


def _lab11(budget, only=None):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    if _r11_module() is None:
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, page, kvs, reps, sliding, route, vars_) in enumerate(_LAB11_SHAPES):
        if only is not None and tag not in only:
            continue
        if time.time() - t0 > budget:
            print(f"LAB11 skip {tag}: budget", flush=True)
            continue
        try:
            data, gen, max_pages = _lab11_data(batch, ctx, length, spread, page, kvs, dev, 11000 + si, sliding)
            cfg = data["config"]
            var = _lab11_variants(cfg, data["page_table"].shape, route, vars_)
            fns = [(lambda c=c: _run_r11(data, c[1]) if c[0] == "r11" else kernel_fn(data)) for _, c, _ in var]
            gs, outs = [], []
            for fn in fns:
                g, o = _lab11_capture(fn)
                gs.append(g)
                outs.append(o)
            nv = len(var)
            bad, errs, diff, ts = [0] * nv, [0.0] * nv, [0.0] * nv, [[] for _ in range(nv)]
            for r in range(reps):
                if time.time() - t0 > budget + 60:
                    reps = r
                    break
                if r > 0:
                    _lab11_refresh(data, gen, ctx, spread, max_pages)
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
                sl = data["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl.argmax()), r % batch})
                refs, kerr = _lab11_ref(data, bs)
                for i in range(nv):
                    err = _lab11_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    d = float((outs[i].float() - outs[0].float()).abs().max())
                    diff[i] = max(diff[i], d if d == d else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
            med = [sorted(t)[len(t) // 2] for t in ts]
            parts = []
            for i, (n, c, wc) in enumerate(var):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(reps))
                parts.append(f"{n} {med[i]:.2f} x{rat[len(rat) // 2]:.3f} b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}")
                nbad_all += bad[i]
            print(f"LAB11 {tag} [{_fmt(var[0][1])}; r11 {_fmt(('wv9', var[1][2])) if nv > 1 else '-'}] n{reps} | "
                  + " | ".join(parts), flush=True)
            del gs, outs, data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB11 {tag} failed: {type(e).__name__}: {str(e)[:240]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB11 done {time.time() - t0:.1f}s, bad replays {nbad_all}", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab11(300.0 if (_M1["mod"] is not None and _M2["mod"] is not None) else 150.0)
    except Exception as _e:  # noqa: BLE001
        print(f"LAB11 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = tail.replace("@@R11_CU@@", "_R11_CU = r'''" + cu + "'''")
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r11 LAB-2 CHECK FILE (never submit): board cand_r10_frozen_fp.py + "
                  "import-time WV9 consumer-variant lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
