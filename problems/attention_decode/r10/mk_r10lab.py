"""Round 10 lab CHECK file (never submit): r10/cand_r10_base.py (= cand_r9_frozen_b.py routes, M1/M2 combined builds,
merge_t compiled but unused by the routes) + an appended import-time lab (sm_90 only):
  NEARBY: full-layer verify shapes around and between the scored ones (WV9 span-guard edges, mixed spreads with many
  empty splits, B 1/2/4/8/16/24/32/40, q_len 4-7, pages 16/64, kv_scale 1/64, ctx just past the guard) -- the file's
  own route vs WV9 forced (frozen configs, 128 // B splits; BN64 OVL at B1) vs WV9 + merge_t vs the route the file
  would take without WV9 (r8 table / h128 / hyb). Judge-like: each variant captured ONCE as a CUDA graph; every
  replay gets fresh inputs written into the captured tensors (new lengths from the shape's spread, new page table,
  cache rows and qkv), a 512 MB read before it (cold L2), and its output reference-checked (FP32 torch attention with
  the same E4M3 queries, attending the new rows as stored; the longest request + a rotating one per replay, all
  requests on the first replay). Paired: per replay all variants in rotated order; ratio = board / variant.
usage: python r10/mk_r10lab.py <base.py> <out.py>
"""
import hashlib
import sys

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_m2_module" in base and "wv9m_launch" in base

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-10 attention lab -- nearby full-verify robustness of WV9 + merge_t
# Everything above is r10/cand_r10_base.py (the r9 frozen_b routes with the combined M1 / M2 builds). Nothing here is
# used by kernel_fn. Inert on other GPUs.
_LAB10_SHAPES = [  # (tag, batch, ctx, q_len, spread, page, kv_scale, reps)
    ("fB16c80", 16, 80000, 8, "agentic", 1, 1.0, 80),       # scored v16 (control: WV9 s8)
    ("fB32c80", 32, 80000, 8, "agentic", 1, 1.0, 80),       # scored v32 (control: WV9 s4)
    ("fB1c80", 1, 80000, 8, "fixed", 1, 1.0, 80),           # scored v1 (control: WV9 s132 BN64)
    ("fB16c64", 16, 64000, 8, "agentic", 1, 1.0, 100),       # guard low edge (span 0.83)
    ("fB16c96", 16, 96000, 8, "agentic", 1, 1.0, 100),       # guard high edge (1.24)
    ("fB32c64", 32, 64000, 8, "agentic", 1, 1.0, 100),
    ("fB32c96", 32, 96000, 8, "agentic", 1, 1.0, 100),
    ("fB1c67", 1, 67000, 8, "fixed", 1, 1.0, 100),           # B1 low edge (0.807)
    ("fB1c103", 1, 103000, 8, "fixed", 1, 1.0, 100),         # B1 high edge (1.241)
    ("fB16kv", 16, 80000, 8, "agentic", 1, 0.015625, 100),
    ("fB16fix", 16, 80000, 8, "fixed", 1, 1.0, 60),
    ("fB16mx17", 16, 16600, 8, "mixed", 1, 1.0, 100),       # mixed: span 4 x ctx = 0.80, many short requests
    ("fB16mx26", 16, 25900, 8, "mixed", 1, 1.0, 100),       # mixed 1.248
    ("fB32mx20", 32, 20000, 8, "mixed", 1, 1.0, 100),
    ("fB1mx20", 1, 20000, 8, "mixed", 1, 1.0, 100),         # B1 mixed: s132 on a short request (empty splits)
    ("fB8c80", 8, 80000, 8, "agentic", 1, 1.0, 30),         # unrouted: h128
    ("fB24c80", 24, 80000, 8, "agentic", 1, 1.0, 30),       # h128
    ("fB40c50", 40, 50000, 8, "agentic", 1, 1.0, 24),       # h128
    ("fB2c80", 2, 80000, 8, "fixed", 1, 1.0, 30),           # hyb
    ("fB4c80", 4, 80000, 8, "agentic", 1, 1.0, 30),         # hyb
    ("fB16c100", 16, 100000, 8, "agentic", 1, 1.0, 30),     # past the guard (1.295): h128
    ("fB32c100", 32, 100000, 8, "agentic", 1, 1.0, 24),
    ("fB16c50", 16, 50000, 8, "agentic", 1, 1.0, 30),       # below the guard: h128
    ("fB16q4", 16, 80000, 4, "agentic", 1, 1.0, 30),        # q_len 4: h128
    ("fB16q7", 16, 80000, 7, "agentic", 1, 1.0, 30),
    ("fB32q5", 32, 80000, 5, "agentic", 1, 1.0, 24),
    ("fB16p16", 16, 80000, 8, "agentic", 16, 1.0, 30),      # page 16: h128
    ("fB16p64kv", 16, 80000, 8, "agentic", 64, 0.015625, 30),
    ("fB1c50", 1, 50000, 8, "fixed", 1, 1.0, 30),           # B1 below the guard: hyb
    ("fB1c120", 1, 120000, 8, "fixed", 1, 1.0, 30),         # B1 above: hyb
]


def _lab10_lengths(gen, batch, ctx, spread, dev):
    if spread == "fixed":
        return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    if spread == "agentic":
        u = torch.rand((batch,), generator=gen, device=dev)
        return (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
    z = torch.randn((batch,), generator=gen, device=dev)
    return (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()


def _lab10_longest(ctx, spread):
    return ctx if spread == "fixed" else (math.ceil(ctx * 1.075) if spread == "agentic" else 4 * ctx)


def _lab10_meta(gen, batch, ctx, length, spread, page, dev, max_pages):
    seq = _lab10_lengths(gen, batch, ctx, spread, dev)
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


def _lab10_data(batch, ctx, length, spread, page, kvs, dev, seed):
    gen = torch.Generator(device=dev).manual_seed(seed)
    max_pages = (_lab10_longest(ctx, spread) + length + page - 1) // page
    total = batch * max_pages
    seq, pt, pos, loc, csl, qkv = _lab10_meta(gen, batch, ctx, length, spread, page, dev, max_pages)
    caches = []
    for _ in range(2):
        c = torch.empty((total, page, 2, 64), dtype=FP8, device=dev)
        flat = c.view(-1, 128)
        for at in range(0, flat.shape[0], 1 << 20):
            n = min(1 << 20, flat.shape[0] - at)
            flat[at:at + n] = (torch.randn((n, 128), generator=gen, device=dev) / kvs).to(FP8)
        caches.append(c)
    sc = torch.full((), kvs, dtype=torch.float32, device=dev)
    data = {"qkv": qkv, "positions": pos, "cache_loc": loc, "cache_seqlens": csl,
            "cu_seqlens_q": torch.arange(0, batch * length + 1, length, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": caches[0], "v_cache": caches[1], "k_scale": sc,
            "v_scale": sc.clone(), "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": length, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                       "page_size": page, "window": 0, "rope_theta": 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": kvs}}
    return data, gen, max_pages


def _lab10_refresh(data, gen, ctx, spread, max_pages):
    cfg = data["config"]
    seq, pt, pos, loc, csl, qkv = _lab10_meta(gen, cfg["batch"], ctx, cfg["q_len"], spread, cfg["page_size"],
                                              data["qkv"].device, max_pages)
    data["seq_lens"].copy_(seq.to(torch.int32))
    data["page_table"].copy_(pt)
    data["positions"].copy_(pos)
    data["cache_loc"].copy_(loc)
    data["cache_seqlens"].copy_(csl)
    data["qkv"].copy_(qkv)


def _lab10_run(c, data):
    if c[0] == "wv9nm":  # DIAGNOSTIC: the main kernel alone (pre-kernel + wv9_kernel, no merge: wrong output)
        ns, cc = c[1]
        cfg = data["config"]
        batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
        qkv = data["qkv"]
        dev = qkv.device
        q8 = _pre(data)
        out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
        ws = torch.empty((batch * ns * 128 * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ns * 128,), dtype=torch.float32, device=dev)
        pt = data["page_table"]
        _wv9_module().wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                                 data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                                 qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(cc),
                                 0, _inv_freq(_dev_state(dev), 0.0, dev), 0, ws, 1)
        return out
    if c[0] == "hyb":
        return _run_hybrid(data, c[1])
    if c[0] == "h128":
        return _run_h128(data, c[1])
    if c[0] == "wv8":
        return _run_wv8(data, c[1])
    if c[0] == "wv9":
        return _run_wv9(data, c[1])
    if c[0] == "c1":
        return _run_c1(data, c[1])
    if c[0] == "wv":
        return _run_wv(data, c[1])
    if c[0] == "sl":
        return _run_sl(data, c[1])
    return _run_k1(data, c[1])


def _lab10_nowv9(cfg, pt_shape):
    c = _table_choice(cfg, pt_shape, _TABLE_R8)
    if c is None or c[0] == "wv9":
        c = ("h128", (0, None)) if (cfg["batch"] >= 8 and _h128_ok(cfg)) else ("hyb", (0, None))
    if c[0] == "wv8" and not (_wv_ok(cfg) and _WV8["mod"] is not None):
        c = ("hyb", (0, None))
    return c


def _lab10_variants(cfg, pt_shape):
    b = cfg["batch"]
    board = _choice(cfg, pt_shape)
    out = [("board", board)]
    if b == 1:
        w = [("wv9", ("wv9", (132, (64, 6, 2, 1, 0))))]
    else:
        ns = max(1, min(192, 128 // b))
        w = [("wv9", ("wv9", (ns, (128, 4, 2, 0, 0))))]
        if ns <= 16:
            w.append(("wv9mt", ("wv9", (ns, (128, 4, 2, 0, 0), "t"))))
        if b <= 4:
            w.append(("wv9bn64", ("wv9", (min(192, 132 // b), (64, 6, 2, 1, 0)))))
    if b in (16, 32) and cfg["q_len"] == 8 and cfg["page_size"] == 1:
        w.append(("diagnm", ("wv9nm", (128 // b, (128, 4, 2, 0, 0)))))
    seen = {_fmt(board)}
    for n, c in w + [("nowv9", _lab10_nowv9(cfg, pt_shape))]:
        if c[0] == "wv9nm":
            if _wv9_ok(cfg, c[1]):
                out.append((n, c))
            continue
        if _fmt(c) not in seen and (c[0] != "wv9" or _wv9_ok(cfg, c[1])):
            seen.add(_fmt(c))
            out.append((n, c))
    return out


def _lab10_capture(fn):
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


def _lab10(budget):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    print(f"LAB10 start budget={budget:.0f}s m1={'ok' if _M1['mod'] is not None else _M1['err']} "
          f"m2={'ok' if _M2['mod'] is not None else _M2['err']} merge_t={'on' if _WV9['mod'] is _M2['mod'] else 'off'}",
          flush=True)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, page, kvs, reps) in enumerate(_LAB10_SHAPES):
        if time.time() - t0 > budget:
            print(f"LAB10 skip {tag}: budget", flush=True)
            continue
        try:
            data, gen, max_pages = _lab10_data(batch, ctx, length, spread, page, kvs, dev, 7100 + si)
            cfg = data["config"]
            pts = data["page_table"].shape
            var = _lab10_variants(cfg, pts)
            gs, outs, bad, errs, ts = [], [], [], [], []
            for n, c in var:
                g, o = _lab10_capture(lambda c=c: _lab10_run(c, data))
                gs.append(g)
                outs.append(o)
                bad.append(0)
                errs.append(0.0)
                ts.append([])
            nv = len(var)
            for r in range(reps):
                if r > 0:
                    _lab10_refresh(data, gen, ctx, spread, max_pages)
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
                    if var[i][0].startswith("diag"):
                        continue
                    sl = data["seq_lens"]
                    bs = list(range(batch)) if r == 0 else sorted({int(sl.argmax()), r % batch})
                    err, kerr = _self_check(data, outs[i], bs, qf8=True)
                    if not err <= 0.03:  # routes with BF16 queries (K1 / SL) sit ~0.08 from the E4M3-query reference
                        err = min(err, _self_check(data, outs[i], bs, qf8=False)[0])
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08):
                        bad[i] += 1
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
            med = [sorted(t)[len(t) // 2] for t in ts]
            parts = []
            for i, (n, c) in enumerate(var):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(reps))
                parts.append(f"{n}={_fmt(c)} {med[i]:.2f}us x{rat[len(rat) // 2]:.3f} bad {bad[i]}/{reps} "
                             f"err {errs[i]:.4f}")
                nbad_all += bad[i]
            sl = data["seq_lens"].long()
            print(f"LAB10 {tag} B{batch} ctx{ctx} L{length} {spread} p{page} kv{kvs:g} (last seq {int(sl.min())}-"
                  f"{int(sl.max())}) | " + " | ".join(parts), flush=True)
            del gs, outs, data
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            print(f"LAB10 {tag} failed: {type(e).__name__}: {str(e)[:240]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB10 done {time.time() - t0:.1f}s, bad replays in total: {nbad_all}", flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        # the combined builds keep prepare short (~90 s); the separate fallback builds take ~195 s more
        _lab10(330.0 if (_M1["mod"] is not None and _M2["mod"] is not None) else 200.0)
    except Exception as _e:  # noqa: BLE001
        print(f"LAB10 failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r10 LAB CHECK FILE (never submit): r10/cand_r10_base.py + "
                  "import-time nearby WV9 / merge_t lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
