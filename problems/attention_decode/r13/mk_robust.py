"""F-d robustness generator (r13, over F-c12). Writes cand_r12_frozen_d.py and r13/cand_robust_lab.py.

F-c12 is not modified. No new load_inline module: the prepare self-test, the 1.70 full-layer span and the
sliding-verify batch extension are dispatch-only. usage: python r13/mk_robust.py
"""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "cand_r12_frozen_c.py"
FROZEN = ROOT / "cand_r12_frozen_d.py"
LAB = HERE / "cand_robust_lab.py"

HEADER = (
    "# r13 robust (r13/mk_robust.py over F-c12 md5 c7ad9960): prepare self-test per adopted route, "
    "full-layer span hi 1.70, sliding verify WV9 through batch 64\n"
)
LAB_HEADER = (
    "# r13 LAB (never submit): F-d routes vs the pre-robust fallback, paired, in prepare. "
    "kernel_fn is the F-d dispatch; the tail only times it.\n"
)

SPAN_OLD = '''# Attended span (page-table capacity, capped at the window) the table was tuned at: the scored contexts are
# 80000 (80001 rows at batch 1, 86001 with the agentic spread); other contexts take the heuristic.
_TUNED_SPAN = {True: 2048, False: 83000}


def _table_choice(cfg, pt_shape, tab=None):
    c = (_TABLE if tab is None else tab).get(_shape_key(cfg))
    if c is None:
        return None
    window = cfg["window"]
    max_tok = pt_shape[1] * cfg["page_size"]
    span = min(max_tok, window) if window else max_tok
    return c if 0.8 <= span / _TUNED_SPAN[window > 0] <= 1.25 else None
'''

SPAN_NEW = '''# Attended span (page-table capacity, capped at the window) the table was tuned at: the scored contexts are
# 80000 (80001 rows at batch 1, 86001 with the agentic spread). ncl and nsplit stay SM-width (132, or 128 // B);
# the tile loop divides the real sequence, and _sl_geom refuses a cluster when those tiles no longer fit in smem.
# r13: the live table keeps an SL or WV9 full layer out to 1.70 x 83000 (~141100 tokens: nearby ctx through
# ~1.6 x 80k, including the agentic +7.5% at 130k). A frozen C1 chunk stays at 1.25: it was tuned at 83k, and
# past that the span-sized heuristic is faster (lab 8cb4bdc5, full d16 / d32 at ctx 130k, ratio 0.914 / 0.908).
# Snapshot tables stay at 1.25. The 1M-token judge test stays outside 1.70. _SPAN_LO is 0.8 except during the
# cheap self-test.
_TUNED_SPAN = {True: 2048, False: 83000}
_SPAN_HI = {True: 1.25, False: 1.70}  # live table; a snapshot tab keeps 1.25
_SPAN_LO = {"v": 0.8}
_ROUTE_OFF = set()  # shape keys the prepare self-test rejected (table and fast heuristics both skip them)
_SV_HI = {"n": 64}  # sliding verify WV9 through this batch (128 // B splits, BN64 OVL, merge_t)
_SELFTEST_EST_S = 8.0  # r12/sim_prepare12.py charges this after _init; the fake clock does not move


def _table_choice(cfg, pt_shape, tab=None):
    c = (_TABLE if tab is None else tab).get(_shape_key(cfg))
    if c is None:
        return None
    window = cfg["window"]
    max_tok = pt_shape[1] * cfg["page_size"]
    span = min(max_tok, window) if window else max_tok
    # Snapshots keep the pre-robust 0.8/1.25 gate. The live table uses _SPAN_HI / _SPAN_LO, except a frozen
    # C1 chunk, which stays at 1.25 so a longer context takes _heuristic_c1.
    lo, hi = (0.8, 1.25) if tab is not None else (_SPAN_LO["v"], _SPAN_HI[window > 0])
    if tab is None and c[0] == "c1":
        hi = 1.25
    return c if lo <= span / _TUNED_SPAN[window > 0] <= hi else None
'''

CHOICE_OLD = '''def _choice0(cfg, pt_shape, no_sl=False):
    c = FORCE if FORCE is not None else _table_choice(cfg, pt_shape)
    if no_sl and c is not None and c[0] == "sl":
        c = _table_choice(cfg, pt_shape, _TABLE_OLD) if FORCE is None else None
    if c is None and FORCE is None and cfg["window"] and cfg["q_len"] > 1 and 16 <= cfg["batch"] <= 40:
        # r10: sliding verify at 16..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t, _pre_kernel_r; labs
        # 41c942ba / ff0698ab: B16 x1.05-1.08 (q_len 4, page 16 + kv, ctx 3K too), B24 x1.38, B32 x1.29, B40 x1.78 vs SL;
        # B8 x1.02 stays on SL); _choice falls back to the SL / r8 routes if WV9 is unusable
        w = ("wv9", (128 // cfg["batch"], (64, 6, 2, 1, 0), "t"))
'''

CHOICE_NEW = '''def _choice0(cfg, pt_shape, no_sl=False):
    # A rejected self-test skips the table and the fast heuristics together. Dropping only the table key would
    # let the same WV9 / SL heuristic re-select the bad route. FORCE still wins (sanitizers call _run_* directly).
    off = FORCE is None and _shape_key(cfg) in _ROUTE_OFF
    c = FORCE if FORCE is not None else (None if off else _table_choice(cfg, pt_shape))
    if no_sl and c is not None and c[0] == "sl":
        c = _table_choice(cfg, pt_shape, _TABLE_OLD) if FORCE is None else None
    if c is None and not off and FORCE is None and cfg["window"] and cfg["q_len"] > 1 \\
            and 16 <= cfg["batch"] <= _SV_HI["n"]:
        # r10: sliding verify at 16..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t, _pre_kernel_r; labs
        # 41c942ba / ff0698ab: B16 x1.05-1.08 (q_len 4, page 16 + kv, ctx 3K too), B24 x1.38, B32 x1.29, B40 x1.78 vs SL;
        # B8 x1.02 stays on SL); _choice falls back to the SL / r8 routes if WV9 is unusable.
        # r13: the same config through batch 64 (b48 / b56 / b64 -> 2 splits, 96..128 CTAs; merge_t allows <= 16).
        # _SL_MAXB[verify] stays 40, so 41..64 do not also take the SL heuristic. A failed self-test clamps
        # _SV_HI["n"] back to 40.
        w = ("wv9", (128 // cfg["batch"], (64, 6, 2, 1, 0), "t"))
'''

SL_OLD = '''    if (c is None and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
'''

SL_NEW = '''    if (c is None and not off and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
'''

FULL_OLD = '''    if c is None and FORCE is None and not cfg["window"] and cfg["q_len"] > 1 and torch.cuda.is_available():
'''

FULL_NEW = '''    if c is None and not off and FORCE is None and not cfg["window"] and cfg["q_len"] > 1 and torch.cuda.is_available():
'''

INIT_OLD = '''            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
    print("[table] " + "; ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]}:{_fmt(c)}" for k, c in sorted(_TABLE.items())),
          flush=True)
'''

INIT_NEW = '''            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
    try:
        _route_selftest()
    except Exception as e:  # noqa: BLE001 -- a test bug must not abort _init (the builds already succeeded)
        print(f"[selftest] aborted {type(e).__name__}: {e}", flush=True)
    print("[table] " + "; ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]}:{_fmt(c)}" for k, c in sorted(_TABLE.items())),
          flush=True)
'''

SELFTEST = r'''
def _cuda_real():
    """True only when a tensor allocated here is a CUDA tensor. sim_prepare copies torch.empty and replaces
    torch.device with a lambda that returns "cpu", so hasattr(torch, "empty") is not a CUDA check."""
    if not torch.cuda.is_available():
        return False
    try:
        t = torch.empty(1, device="cuda")
    except Exception:  # noqa: BLE001
        return False
    return bool(getattr(t, "is_cuda", False))


def _geom_probe():
    """Schedulability of the widened full-layer window. Does not deny a route: _sl_usable remains the backstop."""
    if not _cuda_real():
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    optin = int(torch.cuda.get_device_properties(dev).shared_memory_per_block_optin)
    sc = (2, 0, 8, 132, 1, 1, 1, 0)  # frozen full d1: n2 / c132 / push / PIPE / SW
    cfg = {"window": 0, "batch": 1, "q_len": 1, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
           "page_size": 1}
    saved = _SPAN_HI[False]
    bits = [f"optin={optin}"]
    try:
        for ctx in (110000, 130000, 141000):
            pt = (1, ctx + 1)  # _synth's page count at batch 1, q_len 1, page 1
            span = pt[1] * cfg["page_size"]
            ratio = span / _TUNED_SPAN[False]
            _SPAN_HI[False] = 1.25
            old = _choice(cfg, pt)
            _SPAN_HI[False] = saved
            new = _choice(cfg, pt)
            gm = _sl_geom(dev, 1, 0, span, *sc)
            gtxt = "unsched" if gm is None else f"smem={gm[1]} ns={gm[0]} ncl={gm[4]}"
            bits.append(f"fd1@{ctx} ratio={ratio:.3f} old={_fmt(old)} new={_fmt(new)} {gtxt} pages={pt[1]}")
        for label, batch, ctx in (("fd16", 16, 130000), ("fd32", 32, 130000)):
            longest = math.ceil(ctx * 1.075)
            pt = (batch, longest + 1)
            cfg["batch"] = batch
            bits.append(f"{label}@{ctx} {_fmt(_choice(cfg, pt))}")
    finally:
        _SPAN_HI[False] = saved
    for b in (40, 48, 56, 64):
        bits.append(f"sv{b}:nsplit={128 // b}")
    print("[geom] " + " | ".join(bits), flush=True)


# (tag, batch, q_len, sliding, ctx, expected family, kind). kind "route" denies that shape key, "wide" clamps
# the batch-64 extension if either wide case fails, "report" only prints (b40 is the already-shipped path).
# Full-layer ctx is below the 0.8 span floor on purpose: _route_selftest drops _SPAN_LO for the launch so the
# frozen config actually runs. The config does not depend on ctx (the tile loop divides the real sequence).
# 12288 full-d1 tokens give every one of the 264 splits a tile (ntile = ceil(12288/32) = 384 >= 2*132).
_ST_CASES = (
    ("sd1", 1, 1, True, 2048, "sl", "route"),
    ("sd16", 16, 1, True, 2048, "sl", "route"),
    ("sd32", 32, 1, True, 2048, "sl", "route"),
    ("sv1", 1, 8, True, 2048, "wv", "route"),
    ("sv16", 16, 8, True, 2048, "wv9", "route"),
    ("sv32", 32, 8, True, 2048, "wv9", "route"),
    ("sv40", 40, 8, True, 512, "wv9", "report"),
    ("fd1", 1, 1, False, 12288, "sl", "route"),
    ("fd16", 16, 1, False, 2048, "c1", "route"),
    ("fd32", 32, 1, False, 2048, "c1", "route"),
    ("fv1", 1, 8, False, 12288, "wv9", "route"),
    ("fv16", 16, 8, False, 2048, "wv9", "route"),
    ("fv32", 32, 8, False, 2048, "wv9", "route"),
    ("sv48", 48, 8, True, 512, "wv9", "wide"),
    ("sv64", 64, 8, True, 512, "wv9", "wide"),
)
_ST_REL = 0.02  # gross-wrong kernels land near 0.5; both qf8 references are tried and the smaller rel is kept
_ST_KREL = 0.05


def _st_rel(x):
    return f"{x:.4f}" if isinstance(x, float) and math.isfinite(x) else "nan"


def _under_sanitizer():
    """compute-sanitizer sets these before exec. The self-test's own launches (ncl 132 included) push racecheck
    past the memory cap; the sanitizer still checks the SL / WV9 kernels on its own shapes."""
    import os
    if os.environ.get("NV_SANITIZER_INJECTION_PORT_BASE"):
        return True
    return "sanitizer" in os.environ.get("NVTX_INJECTION64_PATH", "")


def _route_selftest():
    """One launch per adopted route against the in-file FP32 reference. A mismatch sends that shape to the safe
    route (hyb / c1 / k1). A missing module that already fell off the expected family is a SKIP, not a deny."""
    if _under_sanitizer():
        print("[selftest] skip (compute-sanitizer)", flush=True)
        return
    if not _cuda_real():
        print("[selftest] skip (no cuda tensor)", flush=True)
        return
    t0 = time.time()
    try:
        _geom_probe()
    except Exception as e:  # noqa: BLE001
        print(f"[geom] failed {type(e).__name__}: {str(e)[:180]}", flush=True)
    dev = torch.device("cuda", torch.cuda.current_device())
    wide_bad = False
    for tag, batch, qlen, sliding, ctx, expect, kind in _ST_CASES:
        t1 = time.time()
        status, route, rel, krel = "OK", "?", float("nan"), float("nan")
        key = (sliding, batch, qlen, 16, 2, 1)
        saved_lo = _SPAN_LO["v"]
        _SPAN_LO["v"] = 0.0  # short full-layer ctx still dispatches the frozen config
        data = out = None
        try:
            data = _synth(batch, qlen, sliding, dev, seed=1, ctx=ctx, page=1)
            c = _choice(data["config"], data["page_table"].shape)
            route = _fmt(c)
            if c[0] != expect:
                status = "SKIP"  # module missing or smem refused: the fast path is already not adopted
            else:
                try:
                    out = kernel_fn(data)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001 -- the adopted route threw
                    status = "DENY"
                    route = f"{route} {type(e).__name__}:{str(e)[:80]}"
                if status == "OK":
                    bs = [0] if batch == 1 else [0, batch - 1]
                    r0, k0 = _self_check(data, out, bs, qf8=True)
                    r1, k1 = _self_check(data, out, bs, qf8=False)
                    rel, krel = min(r0, r1), min(k0, k1)
                    if not (math.isfinite(rel) and math.isfinite(krel) and rel <= _ST_REL and krel <= _ST_KREL):
                        status = "DENY"
        except Exception as e:  # noqa: BLE001 -- a harness bug must not deny a scored route
            status = "ERR"
            route = f"{route} {type(e).__name__}:{str(e)[:80]}"
        finally:
            _SPAN_LO["v"] = saved_lo
            del data, out
        if status == "DENY" and kind == "route":
            _ROUTE_OFF.add(key)
        elif status == "DENY" and kind == "wide":
            wide_bad = True
        elif status == "DENY" and kind == "report":
            status = "WARN"
        print(f"[selftest] {tag} {route} rel={_st_rel(rel)} krel={_st_rel(krel)} {status} "
              f"{time.time() - t1:.2f}s", flush=True)
    if wide_bad:
        _SV_HI["n"] = 40
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    print(f"[selftest] done off={sorted(_ROUTE_OFF)} sv_hi={_SV_HI['n']} {time.time() - t0:.2f}s", flush=True)


'''

LAB_TAIL = r'''

# ======== appended (CHECK ONLY, never submit): robustness lab -- F-d routes vs the pre-robust fallback
# The body above is cand_r12_frozen_d.py. kernel_fn is unchanged. This tail times it. Inert unless the device
# is sm_90 or OKC_LABRD is set (local smoke). Deadline constant is exactly the form h200_run_lab.py patches.
import os


def _rd_old_choice(cfg, pt_shape):
    """The route F-c12 would have taken: full-layer span hi 1.25, sliding verify WV9 only through batch 40."""
    saved_hi, saved_n = _SPAN_HI[False], _SV_HI["n"]
    try:
        _SPAN_HI[False] = 1.25
        _SV_HI["n"] = 40
        return _choice(cfg, pt_shape)
    finally:
        _SPAN_HI[False], _SV_HI["n"] = saved_hi, saved_n


def _rd_run(data, c):
    fam = c[0]
    if fam == "hyb":
        return _run_hybrid(data, c[1])
    if fam == "h128":
        return _run_h128(data, c[1])
    if fam == "c1":
        return _run_c1(data, c[1])
    if fam == "wv":
        return _run_wv(data, c[1])
    if fam == "wv8":
        return _run_wv8(data, c[1])
    if fam == "wv9":
        return _run_wv9(data, c[1])
    if fam == "sl":
        return _run_sl(data, c[1])
    return _run_k1(data, c[1])


def _rd_fill(data, gen):
    """New q, K/V and page permutation in the existing buffers. Lengths stay, so the captured route still fits."""
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tmp = torch.randn(qkv.shape, generator=gen, device=qkv.device)
    tmp[..., :hq * 64] *= 2
    tmp[..., hq * 64:(hq + hkv) * 64] *= 2
    qkv.copy_(tmp.to(torch.bfloat16))
    del tmp
    for cache in (data["k_cache"], data["v_cache"]):
        flat = cache.view(-1, hkv * 64)
        for at in range(0, flat.shape[0], 1 << 20):
            n = min(1 << 20, flat.shape[0] - at)
            flat[at:at + n] = torch.randn((n, hkv * 64), generator=gen, device=qkv.device).to(FP8)
    pt, seq = data["page_table"], data["seq_lens"]
    pages_per = ((seq.long() + length + page - 1) // page).tolist()
    total = pt.shape[0] * pt.shape[1]
    perm = torch.randperm(total, generator=gen, device=qkv.device).to(torch.int32)
    pt.fill_(-1)
    o = 0
    for b, n in enumerate(pages_per):
        pt[b, :n] = perm[o:o + n]
        o += n
    pos = seq.long()[:, None] + torch.arange(length, device=qkv.device)
    data["positions"].copy_(pos.reshape(-1))
    loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    data["cache_loc"].copy_(loc.to(data["cache_loc"].dtype))
    data["cache_seqlens"].copy_((seq.long() + length).to(torch.int32))


def _rd_capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    return g, out


def _rd_check(data, out, bs, fam):
    """Smaller of the two query roundings. SL keeps q in f16; WV / WV9 use E4M3; C1's hi/lo pair is in between."""
    first = fam != "sl"
    rel, krel = _self_check(data, out, bs, qf8=first)
    if not (math.isfinite(rel) and math.isfinite(krel) and rel <= 0.03 and krel <= 0.08):
        rel2, krel2 = _self_check(data, out, bs, qf8=not first)
        if math.isfinite(rel2) and (not math.isfinite(rel) or rel2 < rel):
            rel, krel = rel2, krel2
    return rel, krel


def _rd_ci(xs):
    xs = sorted(x for x in xs if math.isfinite(x))
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    k = max(0, int(n / 2 - 0.98 * math.sqrt(n)))
    return xs[n // 2], xs[k], xs[n - 1 - k]


# Nearby first (the holes), then the scored shapes (ratio ~1 if the self-test kept them), then the other
# full-layer neighbours. reps stay small so prepare finishes inside _RD_DEADLINE.
_RD_SHAPES = (
    ("fd1_110", 1, 110000, 1, False, 10),
    ("fd1_130", 1, 130000, 1, False, 10),
    ("fd1_100", 1, 100000, 1, False, 6),
    ("sv48", 48, 50000, 8, True, 10),
    ("sv56", 56, 50000, 8, True, 8),
    ("sv64", 64, 50000, 8, True, 8),
    ("sd1", 1, 80000, 1, True, 6),
    ("fd1", 1, 80000, 1, False, 6),
    ("sv1", 1, 80000, 8, True, 6),
    ("fv1", 1, 80000, 8, False, 6),
    ("sd16", 16, 80000, 1, True, 6),
    ("fd16", 16, 80000, 1, False, 6),
    ("sv16", 16, 80000, 8, True, 6),
    ("fv16", 16, 80000, 8, False, 6),
    ("sd32", 32, 80000, 1, True, 6),
    ("fd32", 32, 80000, 1, False, 6),
    ("sv32", 32, 80000, 8, True, 6),
    ("fv32", 32, 80000, 8, False, 6),
    ("fv1_110", 1, 110000, 8, False, 4),
    ("fv1_130", 1, 130000, 8, False, 4),
    ("fd16_130", 16, 130000, 1, False, 6),
    ("fd32_130", 32, 130000, 1, False, 4),
)
_RD_SCORED = {"sd1", "fd1", "sv1", "fv1", "sd16", "fd16", "sv16", "fv16", "sd32", "fd32", "sv32", "fv32"}
_RD_DEADLINE = 262.0


def _lab_rd(only=None, deadline=_RD_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    print(f"LABRD start {torch.cuda.get_device_name(dev)} deadline {deadline:.0f}s scale {reps_scale}", flush=True)
    flush = torch.empty(512 * 2 ** 20 // 4, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(7)
    nbad_all = 0
    scored = []
    for tag, batch, ctx, qlen, sliding, reps in _RD_SHAPES:
        if only is not None and tag not in only:
            continue
        if time.time() - _IMPORT_T0 > deadline:
            print(f"LABRD stop deadline before {tag} ({time.time() - _IMPORT_T0:.0f}s)", flush=True)
            break
        reps_n = reps if reps_scale == 1.0 else max(2, int(reps * reps_scale))
        graphs = []
        try:
            data = _synth(batch, qlen, sliding, dev, seed=3, ctx=ctx, page=1)
            new_c = _choice(data["config"], data["page_table"].shape)
            old_c = _rd_old_choice(data["config"], data["page_table"].shape)
            g_new, o_new = _rd_capture(lambda: kernel_fn(data))
            g_old, o_old = _rd_capture(lambda: _rd_run(data, old_c))
            graphs = [g_new, g_old]
            sides = (("new", g_new, o_new, new_c), ("old", g_old, o_old, old_c))
            bs = [0] if batch == 1 else [0, batch - 1]
            pairs = []  # one (new_us, old_us) per replay, filled after the sync
            pending = []
            nbad = 0
            worst = 0.0
            for i in range(reps_n):
                _rd_fill(data, gen)
                order = sides if i % 2 == 0 else (sides[1], sides[0])
                ev = {}
                for side_name, g, _out, _c in order:
                    flush.sum()
                    a = torch.cuda.Event(enable_timing=True)
                    b = torch.cuda.Event(enable_timing=True)
                    a.record()
                    g.replay()
                    b.record()
                    ev[side_name] = (a, b)
                pending.append(ev)
                if i % 4 == 0:
                    torch.cuda.synchronize()
                    for side_name, g, out, c in sides:
                        _rd_fill(data, gen)
                        g.replay()
                        torch.cuda.synchronize()
                        rel, krel = _rd_check(data, out, bs, c[0])
                        if math.isfinite(rel):
                            worst = max(worst, rel)
                        if not (math.isfinite(rel) and math.isfinite(krel) and rel <= 0.03 and krel <= 0.08):
                            nbad += 1
                            print(f"LABRD {tag} bad {side_name} rel={rel:.4f} krel={krel:.4f}", flush=True)
            torch.cuda.synchronize()
            for ev in pending:
                nu = ev["new"][0].elapsed_time(ev["new"][1]) * 1e3
                ou = ev["old"][0].elapsed_time(ev["old"][1]) * 1e3
                pairs.append((nu, ou))
            tn = sorted(p[0] for p in pairs)
            to = sorted(p[1] for p in pairs)
            ratios = [o / n for n, o in pairs if n > 0 and math.isfinite(n) and math.isfinite(o)]
            med, lo, hi = _rd_ci(ratios)
            mn = tn[len(tn) // 2] if tn else float("nan")
            mo = to[len(to) // 2] if to else float("nan")
            nbad_all += nbad
            changed = _fmt(new_c) != _fmt(old_c)
            print(f"LABRD {tag} [{_fmt(new_c)}] [{_fmt(old_c)}] n={len(ratios)} "
                  f"med {mn:.2f}/{mo:.2f} us ratio {med:.4f} CI {lo:.4f} {hi:.4f} "
                  f"bad {nbad} rel {worst:.4f}", flush=True)
            if tag in _RD_SCORED:
                scored.append(f"{tag}:{med:.4f}")
                if not (math.isfinite(med) and 0.97 <= med <= 1.03):
                    print(f"LABRD FLAG scored {tag} ratio {med:.4f}", flush=True)
            if changed and math.isfinite(med) and med < 0.97:
                print(f"LABRD SLOWER {tag} ratio {med:.4f}", flush=True)
        except Exception as e:  # noqa: BLE001 -- one shape must not fail the import (the 16 judge tests follow)
            print(f"LABRD {tag} FAIL {type(e).__name__}: {str(e)[:240]}", flush=True)
        finally:
            for g in graphs:
                del g
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
    print(f"LABRD done {time.time() - t0:.1f}s bad {nbad_all} scored {' '.join(scored)}", flush=True)


if torch.cuda.is_available() and (torch.cuda.get_device_capability()[0] == 9 or os.environ.get("OKC_LABRD")):
    _rd_spec = os.environ.get("OKC_LABRD", "")
    _rd_only = None if _rd_spec in ("", "1", "all") else {t for t in _rd_spec.split(",") if t}
    _rd_scale = 1.0 if torch.cuda.get_device_capability()[0] == 9 and _rd_spec == "" else float(
        os.environ.get("OKC_LABRD_SCALE", "0.25"))
    try:
        _lab_rd(only=_rd_only, reps_scale=_rd_scale)
    except Exception as _rd_e:  # noqa: BLE001
        print(f"LABRD failed {type(_rd_e).__name__}: {_rd_e}", flush=True)
'''


def once(src, old, new, label):
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return src.replace(old, new, 1)


def main():
    text = BASE.read_text()
    digest = hashlib.md5(text.encode()).hexdigest()
    if not digest.startswith("c7ad9960"):
        raise SystemExit(f"base is not F-c12 (md5 {digest})")
    src = text
    src = once(src, "# okc: problem=muse_attention_decode\n",
               "# okc: problem=muse_attention_decode\n" + HEADER, "header")
    src = once(src, SPAN_OLD, SPAN_NEW, "span")
    src = once(src, CHOICE_OLD, CHOICE_NEW, "choice")
    src = once(src, SL_OLD, SL_NEW, "sl-heuristic")
    src = once(src, FULL_OLD, FULL_NEW, "full-wv9")
    src = once(src, "def _init():\n", SELFTEST + "def _init():\n", "selftest")
    src = once(src, INIT_OLD, INIT_NEW, "init-call")
    # The consumer fence and the push routes are untouched. NS=1 + push stays absent.
    if src.count("fence.proxy.async") != text.count("fence.proxy.async"):
        raise SystemExit("WV9 consumer fence count changed")
    if "_SL_MAXB = {False: 1 << 30, True: 40}" not in src:
        raise SystemExit("sliding _SL_MAXB was rewritten")
    if "<= _SV_HI[\"n\"]" not in src:
        raise SystemExit("sliding verify cap was not rewritten")
    if src.count("_route_selftest") < 2:
        raise SystemExit("self-test was not inserted")
    FROZEN.write_text(src)
    lab = once(src, HEADER, LAB_HEADER, "lab-header")
    if "_RD_DEADLINE = 262.0" not in LAB_TAIL:
        raise SystemExit("lab deadline constant missing")
    LAB.write_text(lab + LAB_TAIL)
    frozen_md5 = hashlib.md5(src.encode()).hexdigest()
    print(f"wrote {FROZEN.name} md5 {frozen_md5}")
    print(f"wrote {LAB.relative_to(ROOT)} ({LAB.stat().st_size} bytes)")
    if hashlib.md5(BASE.read_text().encode()).hexdigest() != digest:
        raise SystemExit("F-c12 changed while generating")


if __name__ == "__main__":
    main()
