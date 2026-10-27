"""Build r3 candidates: cand_r2a_frozen.py + the SL kernel (r3/sl.cu + r3/sl_host.cu) + SL routing.

usage: python r3/build.py <out.py> [--tune-sl] [--table '<python dict literal of sliding entries>']
  --tune-sl: at import (H200 only), time the r2a_frozen choice against SL configs on the 6 sliding scored
             shapes (judge-like graph replay, cold L2), print the table and use the winners.
  --table:   frozen sliding entries {key: ("sl", (ns, pad)) | old choice}, replacing those of r2a_frozen.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "cand_r2a_frozen.py")

SL_PY = r'''

# ------------------------------------------------------------------- SL (CUDA, tp8 sliding window, r3)

_SL_CU = r"""@@SL_CU@@"""
_SL_DECL = ("void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, "
            "at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L, "
            "int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem, "
            "int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl, "
            "int64_t push);\n"
            "int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw);")
_SL = {"mod": None, "err": None}
_SL_TRUST = {"ok": True}  # cleared if any SL config fails the in-sweep self-check


def _sl_module():
    if _SL["mod"] is None and _SL["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            if major < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            tag = hashlib.sha1((_SL_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _SL["mod"] = load_inline(
                name=f"ad_sl_{tag}", cpp_sources=_SL_DECL, cuda_sources=_SL_CU,
                functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[sl] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _SL["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[sl] build failed: {_SL['err']}", flush=True)
    return _SL["mod"]


def _sl_ok(cfg):
    # sliding window <= 4096, or a full layer (window 0; r4: the key range is split over several clusters)
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 <= cfg["q_len"] <= 8 and 0 <= cfg["window"] <= 4096
            and cfg["page_size"] >= 1 and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


_SL_GEOM: dict = {}
# untuned sliding shapes use SL up to these batch sizes (decode, verify); larger ones keep the r2a_frozen route
_SL_MAXB = {False: @@MAXB1@@, True: @@MAXB8@@}


def _sl_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0):
    """(cluster size, dynamic smem, q offset) for the requested cluster size, else the nearest larger one, else
    the nearest smaller one, whose tiles fit in smem and whose cluster can be scheduled (with the pad if it fits);
    None if nothing fits. Shape-derived only."""
    # nw: 8 warps; 16 = 16-warp verify; 3 = 8-warp decode capped at 80 regs (3 CTAs/SM)
    nw = nw if (nw == 16 and length > 1) or (nw == 3 and length == 1) else 8
    ncl = max(1, int(ncl))
    push = int(bool(push))
    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, push)
    if ncl > 192:  # sl_merge holds up to 32 x 6 partials per row
        return None
    if key in _SL_GEOM:
        return _SL_GEOM[key]
    mod = _sl_module()
    gm = None
    if mod is not None:
        ver = length > 1
        r = 128 if ver else 16
        # keys per request: sliding <= window - 1 cached + the L new ones; full <= the page table's tokens
        ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
        optin = _dev_state(dev).setdefault("optin", torch.cuda.get_device_properties(dev).shared_memory_per_block_optin)
        # partials, then the decode warp-merge scratch / 16-warp half-merge scratch / DSMEM staging
        stg = (r + 16) * 65 * 4  # DSMEM staging: up to R + NS - 1 (row, rank) pairs
        if push:  # no pull staging in the tile region (the push staging is a dedicated region after q)
            stg = 0
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, stg) if nw == 16 else (0 if ver else 8 * 8 * 66 * 4) + stg)
        order = [ns] + [n for n in (1, 2, 4, 8, 16) if n > ns] + [n for n in (8, 4, 2, 1) if n < ns]
        for n in order:
            if ver and n < 4 or n > 16 or n < 1:
                continue
            maxt = -(-ntile // (n * ncl))
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0), pad)
            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw, ncl, push)
                break
    _SL_GEOM[key] = gm
    return gm


def _heuristic_sl(cfg, pt_shape):
    """SL cluster size for sliding shapes outside the tuned table, from checks 2e0dda1dd5fd4c01 / b3dde664e8a7471f
    (decode: n16 at batch 1, n6 at 16, n7 at 32; verify: n16(/w16) at batch 1, n6/w16 at 16, n7 at 32: with 2 CTAs
    per SM only 30 clusters of 8 are co-resident, 32 of 7, 39 of 6)."""
    batch, length = cfg["batch"], cfg["q_len"]
    if batch <= 2:
        return (16, 0)
    if length == 1:
        return (8, 0) if batch <= 8 else ((6, 0) if batch <= 24 else (7, 0))
    if batch <= 8:
        return (16, 0) if batch <= 4 else (8, 0)
    # 16-warp verify runs 1 CTA/SM: 17 co-resident clusters of 6
    return (6, 0, 16) if batch <= 16 else ((6, 0) if batch <= 24 else (7, 0))


# SL config: (cluster size = CTAs per request, smem pad in bytes to cap CTAs per SM[, warps: 8 or 16 (verify),
# 3 = decode at 3 CTAs/SM[, clusters per request (full layers: partials merged by a second, PDL-launched kernel)]])
def _run_sl(data, sc):
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1],
                                               sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,
                                               sc[4] if len(sc) > 4 else 0)
    invf = _inv_freq(_dev_state(dev), cfg["rope_theta"], dev)  # zeros without RoPE: rotation by 0 is exact
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    _sl_module().sl_launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                           data["k_scale"], data["v_scale"], invf, out, batch, length, qkv.stride(1), pt.stride(0),
                           page, window if window else 1 << 30, ns, smem, qs_off,
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, ws, wsl, ncl, push)
    return out


def _sl_usable(cfg, pt_shape, sc):
    return (_SL_TRUST["ok"] and _sl_ok(cfg) and _sl_module() is not None and torch.cuda.is_available()
            and _sl_geom(torch.device("cuda", torch.cuda.current_device()), cfg["q_len"], cfg["window"],
                         pt_shape[1] * cfg["page_size"], sc[0], sc[1], sc[2] if len(sc) > 2 else 8,
                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0) is not None)

'''

CHOICE_OLD = '''def _choice(cfg, pt_shape):
    c = FORCE if FORCE is not None else _table_choice(cfg, pt_shape)
'''
CHOICE_NEW = '''def _choice(cfg, pt_shape):
    c = _choice0(cfg, pt_shape)
    if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
        c = _choice0(cfg, pt_shape, no_sl=True)
    return c


def _choice0(cfg, pt_shape, no_sl=False):
    c = FORCE if FORCE is not None else _table_choice(cfg, pt_shape)
    if no_sl and c is not None and c[0] == "sl":
        c = _table_choice(cfg, pt_shape, _TABLE_OLD) if FORCE is None else None
    if (c is None and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
        # sliding shapes outside the table: SL (one launch, cluster/DSMEM merge) in the batch range it won
        c = ("sl", _heuristic_sl(cfg, pt_shape))
'''

KFN_OLD = '''    if c[0] == "c1":
        return _run_c1(data, c[1])
    return _run_k1(data, c[1])'''
KFN_NEW = '''    if c[0] == "c1":
        return _run_c1(data, c[1])
    if c[0] == "sl":
        return _run_sl(data, c[1])
    return _run_k1(data, c[1])'''

FMT_OLD = '''def _fmt(c):
'''
FMT_NEW = '''def _fmt(c):
    if c[0] == "wv":
        return (f"wv/s{c[1][0]}" + ("/d" if c[1][1] & 1 else "") + ("/f" if c[1][1] & 2 else "")
                + ("/nf" if c[1][1] & 4 else "") + ("/t" if c[1][1] & 8 else "") + ("/b" if c[1][1] & 16 else ""))
    if c[0] == "sl":
        return (f"sl/n{c[1][0]}" + (f"/pad{c[1][1] // 1024}k" if c[1][1] else "")
                + (("/m3" if c[1][2] == 3 else f"/w{c[1][2]}") if len(c[1]) > 2 and c[1][2] != 8 else "")
                + (f"/c{c[1][3]}" if len(c[1]) > 3 and c[1][3] > 1 else "")
                + ("/p" if len(c[1]) > 4 and c[1][4] else ""))
'''

TUNE_SL_PY = r'''

def _tune_sl(budget=150.0):
    """Sliding scored shapes: the r2a_frozen choice vs SL configs, judge-like timing (graph replay, cold L2).
    Each config is self-checked against an FP32 torch reference first (SL keeps q in f16)."""
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines, bad, table = [f"[sl-cal] empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"], [], {}
    sl_ok = _sl_module() is not None
    pad1 = 120 * 1024  # > half the SM's smem: one CTA per SM
    if sl_ok:  # max co-resident clusters (L, cluster size, smem)
        occ = [(l_, n_, sm_, w_, _sl_module().sl_clusters(l_, n_, sm_, w_)) for l_, n_, sm_, w_ in
               ((1, 16, 34816, 8), (1, 16, pad1, 8), (1, 8, 67584, 8), (1, 8, 67584, 3), (1, 16, 34816, 3),
                (1, 4, 133120, 8), (8, 16, 57344, 8), (8, 8, 90112, 8), (8, 4, 155648, 8), (8, 8, 90112, 16),
                (8, 4, 155648, 16), (8, 6, 90112, 8), (8, 7, 90112, 8), (1, 6, 90112, 8))]
        lines.append("[sl-occ] " + " ".join(f"L{a}/n{b}/{c // 1024}k/w{w}:{d}" for a, b, c, w, d in occ))
    cfgs = {
        (1, 1): [(16, 0), (8, 0), (16, pad1), (4, 0), (12, 0), (16, 0, 8, 1, 1), (8, 0, 8, 1, 1), (12, 0, 8, 1, 1)],
        (16, 1): [(8, 0), (16, 0), (4, 0), (6, 0), (6, 0, 8, 1, 1), (8, 0, 8, 1, 1), (5, 0)],
        (32, 1): [(8, 0), (6, 0), (7, 0), (5, 0), (6, 0, 8, 1, 1), (7, 0, 8, 1, 1), (8, 0, 3)],
        (1, 8): [(16, 0), (8, 0), (16, 0, 16), (12, 0), (8, 0, 8, 4), (16, 0, 16, 1, 1), (8, 0, 8, 4, 1),
                 (16, 0, 8, 1, 1)],
        (16, 8): [(6, 0), (5, 0), (6, 0, 16), (6, 0, 16, 1, 1), (8, 0, 8, 1, 1), (6, 0, 8, 1, 1)],
        (32, 8): [(7, 0), (6, 0), (6, 0, 16), (7, 0, 8, 1, 1), (6, 0, 16, 1, 1)],
        # full layers, batch 1 (r4): (cluster, pad, warps, clusters per request)
        ("f", 1, 1): [(2, 0, 8, 132), (8, 0, 8, 30), (16, 0, 8, 14), (2, 0, 8, 132, 1), (8, 0, 8, 30, 1),
                      (4, 0, 8, 66, 1), (4, 0, 3, 90)],
        ("f", 1, 8): [(4, 0, 16, 30), (8, 0, 8, 30), (16, 0, 8, 14), (4, 0, 16, 33), (6, 0, 16, 22)],
    }
    for si, (sliding, batch, length) in enumerate(((True, 1, 1), (True, 1, 8), (True, 16, 1), (True, 16, 8),
                                                   (True, 32, 1), (True, 32, 8), (False, 1, 1), (False, 1, 8))):
        if time.time() - t0 > budget:
            lines.append(f"[skip] {'slide' if sliding else 'full'} B{batch} L{length}: budget")
            continue
        key = (sliding, batch, length, 16, 2, 1)
        data = _synth(batch, length, sliding, dev, seed=101 + si)
        win = data["config"]["window"]
        bs = sorted({0, batch - 1})
        res = []
        occs = []

        def trial(c, rr=False):
            try:
                if c[0] == "sl":
                    if not _sl_usable(data["config"], data["page_table"].shape, c[1]):
                        bad.append(f"NOFIT {_fmt(c)} B{batch}L{length}")
                        return None
                    gm = _sl_geom(dev, length, win, data["page_table"].shape[1], *c[1])
                    if gm[0] != c[1][0]:  # the geometry moved to another cluster size: record what runs
                        c = ("sl", (gm[0],) + tuple(c[1][1:]))
                        if not rr and any(r[1] == c for r in res):
                            return None
                    if not rr:
                        occs.append(f"{_fmt(c)}:{gm[1] // 1024}k:{_sl_module().sl_clusters(length, gm[0], gm[1], gm[3])}")
                    fn = lambda: _run_sl(data, c[1])  # noqa: E731
                elif c[0] == "hyb":
                    fn = lambda: _run_hybrid(data, c[1])  # noqa: E731
                elif c[0] == "c1":
                    fn = lambda: _run_c1(data, c[1])  # noqa: E731
                else:
                    fn = lambda: _run_k1(data, c[1])  # noqa: E731
                if not rr:
                    out = fn()
                    torch.cuda.synchronize()
                    err, kerr = _self_check(data, out, bs, qf8=c[0] != "sl")
                    lim = 0.06 if c[0] == "hyb" else 0.03
                    if not (err < lim and kerr < 0.1):
                        bad.append(f"BAD {_fmt(c)} B{batch}L{length} err={err:.3g}/{kerr:.3g}")
                        if c[0] == "sl":
                            _SL_TRUST["ok"] = False
                        return None
                t = _graph_time(fn, flush)
                res.append((t, c, rr))
                return t
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {_fmt(c)} B{batch}L{length}: {type(e).__name__}: {str(e)[:120]}")
                return None

        base = _TABLE_OLD.get(key)
        if base is not None and (base[0] != "hyb" or _HAS_FA3):
            trial(base)
        if sl_ok:
            for sc in cfgs[(batch, length) if sliding else ("f", batch, length)]:
                trial(("sl", sc))
        first = sorted((r for r in res if not r[2]), key=lambda r: r[0])
        # re-time the incumbent and the two best SL configs (alternating) to reduce noise
        sls = [r[1] for r in first if r[1][0] == "sl"][:2]
        for _ in range(2):
            for c in ([base] if base is not None and any(r[1] == base for r in first) else []) + sls:
                trial(c, rr=True)
        agg = {}
        for t, c, _ in res:
            agg.setdefault(c, []).append(t)
        ranked = sorted(((sorted(v)[len(v) // 2], c, len(v)) for c, v in agg.items()), key=lambda x: x[0])
        if ranked:
            table[key] = ranked[0][1]
        bt = next((t for t, c, n in ranked if c == base), float("nan"))
        lines.append(f"{'slide' if sliding else 'full'} B{batch:<2} L{length} | old {_fmt(base) if base else '-'} {bt:.2f} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}(x{n})" for t, c, n in ranked[:12]))
        lines.append(f"[sl-occ] B{batch} L{length} " + " ".join(occs))
        del data
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"[tune-sl] {time.time() - t0:.1f}s torch {torch.__version__} fa3={_HAS_FA3} {torch.cuda.get_device_name()}",
          flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune-sl] {len(bad)} rejected: " + " | ".join(bad[:12]) + f" | sl trusted={_SL_TRUST['ok']}", flush=True)
    if not _SL_TRUST["ok"]:
        table = {k: v for k, v in table.items() if v[0] != "sl"}
    print(f"[sl-table] {table!r}", flush=True)
    return table
'''

LAB_PY = r'''

LAB_SL = True  # check runs only: phase profile of SL (globaltimer stamps, an instrumented second build)


def _lab_sl(table, budget=60.0):
    """Per sliding scored shape, SL's winning (or default) config built with -DSL_PROF: thread 0 of each CTA
    stamps %globaltimer at 12 points; 7 cold-L2 runs; per phase the median over runs of (min, max) over CTAs,
    in us from the earliest CTA start. Synthetic inputs; nothing here is used by kernel_fn."""
    t0 = time.time()
    try:
        import hashlib

        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        src = "#define SL_PROF 1\n" + _SL_CU
        tag = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
        labmod = load_inline(name=f"ad_slp_{tag}", cpp_sources=_SL_DECL + "\nvoid sl_prof_set(at::Tensor buf);",
                             cuda_sources=src, functions=["sl_launch", "sl_clusters", "sl_prof_set"],
                             extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    except Exception as e:  # noqa: BLE001
        print(f"LAB sl build failed: {type(e).__name__}: {str(e)[-200:]}", flush=True)
        return
    print(f"LAB sl prof build {time.time() - t0:.1f}s", flush=True)
    names = ["start", "seq", "kvissue", "newkv", "qnorm", "kvland", "tiles", "part", "cbar1", "merge", "store", "exit"]
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    saved = _SL["mod"]
    try:
        _SL["mod"] = labmod
        _SL_GEOM.clear()
        for si, (sliding, batch, length) in enumerate(((True, 1, 1), (True, 1, 8), (True, 16, 1), (True, 16, 8),
                                                       (True, 32, 1), (True, 32, 8), (False, 1, 1), (False, 1, 8))):
            if time.time() - t0 > budget:
                break
            key = (sliding, batch, length, 16, 2, 1)
            c = table.get(key)
            cs = [c] if c is not None and c[0] == "sl" else []
            if sliding:
                cs.append(("sl", _heuristic_sl({"batch": batch, "q_len": length}, None)))
            if not cs:
                continue
            data = _synth(batch, length, sliding, dev, seed=201 + si)
            for c in cs[:2] if cs[0] != cs[-1] else cs[:1]:
                gm = _sl_geom(dev, length, data["config"]["window"], data["page_table"].shape[1], *c[1])
                if gm is None:
                    continue
                n_cta = gm[0] * batch * gm[4]
                buf = torch.zeros(n_cta * 16, dtype=torch.int64, device=dev)
                labmod.sl_prof_set(buf)
                runs = []
                for _ in range(7):
                    buf.zero_()
                    flush.sum()
                    _run_sl(data, c[1])
                    torch.cuda.synchronize()
                    st = buf.view(n_cta, 16)[:, :12].double()
                    base = st[:, 0].min()
                    runs.append(torch.stack([(st - base).min(0).values, (st - base).max(0).values], 1) / 1000.0)
                labmod.sl_prof_set(torch.empty(0, dtype=torch.int64, device=dev))
                med = torch.stack(runs).median(0).values
                print(f"LAB slprof {'s' if sliding else 'f'}B{batch} L{length} {_fmt(('sl', (gm[0],) + tuple(c[1][1:])))} smem={gm[1] // 1024}k | "
                      + " ".join(f"{nm}={med[i, 0]:.2f}/{med[i, 1]:.2f}" for i, nm in enumerate(names)), flush=True)
            del data
            torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        print(f"LAB sl failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    finally:
        _SL["mod"] = saved
        _SL_GEOM.clear()
    print(f"LAB sl done {time.time() - t0:.1f}s", flush=True)
'''

INIT_OLD = '''    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:'''
INIT_NEW = '''    if torch.cuda.get_device_capability(dev)[0] >= 9:
        _sl_module()
    if TUNE_SL and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _TABLE.update(_tune_sl())
        except Exception as e:  # noqa: BLE001
            print(f"[tune-sl] failed: {type(e).__name__}: {e}", flush=True)
    if globals().get("LAB_SL") and torch.cuda.get_device_capability(dev)[0] == 9:
        _lab_sl(_TABLE)
    if globals().get("_lab_wv") and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _lab_wv()
        except Exception as e:  # noqa: BLE001
            print(f"LAB wv failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:'''


WV_PY = r'''

# ------------------------------------------------------------------- WV (lab only, r4): WGMMA full-layer verify
_WV_CU = rQQQ@@WV_CU@@QQQ
_WV_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
            "at::Tensor qkv, "
            "at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, int64_t L, "
            "int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, int64_t variant, "
            "int64_t window, at::Tensor invf, int64_t rope);")
_WV = {"mod": None, "err": None}


def _wv_module():
    if _WV["mod"] is None and _WV["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WV_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV["mod"] = load_inline(name=f"ad_wv_{tag}", cpp_sources=_WV_DECL, cuda_sources=_WV_CU,
                                     functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv] build failed: {_WV['err']}", flush=True)
    return _WV["mod"]


def _wv_ok(cfg):
    # full layers, and (r4) sliding windows up to 4096 (RoPE in the fused prologue or the pre-kernel)
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 0 <= cfg["window"] <= 4096 and 2 <= cfg["q_len"] <= 8
            and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


# WV config: (splits per request, variant: bit 0 = PV deferred one tile with V^T double-buffered, bit 1 = fused
# prologue: q norm/quantize and the new K/V rows in the kernel, no pre-kernel)
def _run_wv(data, wc):
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)  # pre-kernel: q -> E4M3 [T][16][64], new K/V -> cache
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"],
                           data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit, qkv.stride(1),
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant, cfg["window"],
                           _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])))
    return out


@@WVLAB@@
def _lab_wv(budget=150.0):
    # Verify on the WGMMA prototype vs the current choice (synthetic scored-like inputs, cold L2, graph replay):
    # full layers B1/16/32 and (r4) sliding layers B1/16/32. Each WV config is self-checked first (FP32 torch attention
    # with the same E4M3 queries); nothing here is used by kernel_fn.
    t0 = time.time()
    if _wv_module() is None:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    print(f"LAB wv empty={_graph_time(lambda: tiny.add_(1), flush):.2f}", flush=True)
    plan = [(False, 1, (132, 192), (1, 17, 19, 9, 5)), (False, 16, (16, 33), (1, 17, 19, 9, 5)),
            (False, 32, (8, 16), (1, 17, 19, 9, 5)), (True, 1, (33, 16), (3, 19, 11, 7)),
            (True, 16, (8, 4), (3, 19, 11, 7)), (True, 32, (4, 8), (3, 19, 11, 7))]
    for si, (sliding, batch, splits, variants) in enumerate(plan):
        if time.time() - t0 > budget:
            print(f"LAB wv skip {'s' if sliding else 'f'}B{batch}: budget", flush=True)
            continue
        key = (sliding, batch, 8, 16, 2, 1)
        data = _synth(batch, 8, sliding, dev, seed=301 + si)
        bs = sorted({0, batch - 1})
        res = []
        base = _TABLE.get(key) if sliding else _TABLE_OLD.get(key)
        try:
            if base is not None:
                fnb = {"hyb": _run_hybrid, "h128": _run_h128, "c1": _run_c1, "k1": _run_k1, "sl": _run_sl}[base[0]]
                res.append((_graph_time(lambda: fnb(data, base[1]), flush), _fmt(base), ""))
        except Exception as e:  # noqa: BLE001
            print(f"LAB wv base {key} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        ok = True
        for ns in splits:
            for var in variants:
                try:
                    out = _run_wv(data, (ns, var))
                    torch.cuda.synchronize()
                    err, kerr = _self_check(data, out, bs, qf8=True)
                    t = _graph_time(lambda: _run_wv(data, (ns, var)), flush)
                    res.append((t, _fmt(("wv", (ns, var))), f"err={err:.3g}/{kerr:.3g}"))
                except Exception as e:  # noqa: BLE001
                    print(f"LAB wv {key} s{ns} v{var} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    ok = False
                    break
            if not ok:
                break
        # re-time the incumbent and the best two WV configs once more (alternating)
        wvs = sorted((r for r in res if r[1].startswith("wv/")), key=lambda r: r[0])[:2]
        extra = []
        for r in ([res[0]] if res and not res[0][1].startswith("wv/") else []) + wvs:
            c = r[1]
            try:
                if c.startswith("wv/"):
                    wc = (int(c.split("/")[1][1:]), (1 if "/d" in c else 0) + (2 if "/f" in c else 0)
                          + (4 if "/nf" in c else 0) + (8 if "/t" in c else 0) + (16 if "/b" in c else 0))
                    extra.append((_graph_time(lambda: _run_wv(data, wc), flush), c + "*", ""))
                else:
                    extra.append((_graph_time(lambda: fnb(data, base[1]), flush), c + "*", ""))
            except Exception:  # noqa: BLE001
                pass
        print(f"LAB wv {'s' if sliding else 'f'}B{batch} L8 | "
              + " ".join(f"{t:.2f}:{c}{'(' + e + ')' if e else ''}" for t, c, e in res + extra), flush=True)
        del data
        torch.cuda.empty_cache()
    # nearby shapes: correctness only
    for (batch, ctx, length, page) in ((4, 3000, 8, 64), (2, 20000, 5, 1), (1, 100, 8, 16), (3, 9000, 2, 1)):
        try:
            data = _synth(batch, length, False, dev, seed=401 + batch, ctx=ctx, page=page)
            for var in (0, 1, 3):
                out = _run_wv(data, (8, var))
                torch.cuda.synchronize()
                err, kerr = _self_check(data, out, list(range(batch)), qf8=True)
                print(f"LAB wv check B{batch} ctx{ctx} L{length} page{page} s8 v{var}: err={err:.3g}/{kerr:.3g}",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"LAB wv check B{batch} ctx{ctx} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    del flush
    torch.cuda.empty_cache()
    print(f"LAB wv done {time.time() - t0:.1f}s", flush=True)
'''


def main():
    out = sys.argv[1]
    tune_sl = "--tune-sl" in sys.argv
    lab = "--lab" in sys.argv
    table = None
    if "--table" in sys.argv:
        table = sys.argv[sys.argv.index("--table") + 1]
    s = open(SRC).read()
    cu = open(os.path.join(HERE, "sl.cu")).read() + open(os.path.join(HERE, "sl_host.cu")).read()
    assert '"""' not in cu
    maxb = {"1": "1 << 30", "8": "1 << 30"}
    if "--sl-maxb" in sys.argv:  # e.g. "1:8,8:64"
        for kv in sys.argv[sys.argv.index("--sl-maxb") + 1].split(","):
            k, v = kv.split(":")
            maxb[k] = v
    sl_py = SL_PY.replace("@@SL_CU@@", cu).replace("@@MAXB1@@", maxb["1"]).replace("@@MAXB8@@", maxb["8"])

    def rep(a, b):
        nonlocal s
        assert s.count(a) == 1, a[:80]
        s = s.replace(a, b)

    rep("TUNE = False\n", f"TUNE = False\nTUNE_SL = {tune_sl}  # r3: A/B the sliding shapes at import (check runs only)\n")
    rep('''A hybrid path (fused pre-kernel''', '''r3: sliding-window shapes (tp8) can use SL, a compact one-launch CUDA kernel: a thread-block cluster per
request splits the window, every K/V tile is issued at once, the new tokens are the continuation of the key
sequence, and the split partials merge over DSMEM (no workspace, no atomics); see _SL_CU.
A hybrid path (fused pre-kernel''')
    rep("\n# ------------------------------------------------------------------------------ hybrid: pre + FA3 + post\n",
        sl_py + "\n# ------------------------------------------------------------------------------ hybrid: pre + FA3 + post\n")
    rep(CHOICE_OLD, CHOICE_NEW)
    rep("def _table_choice(cfg, pt_shape):\n    c = _TABLE.get(_shape_key(cfg))",
        "def _table_choice(cfg, pt_shape, tab=None):\n    c = (_TABLE if tab is None else tab).get(_shape_key(cfg))")
    rep(KFN_OLD, KFN_NEW)
    rep(FMT_OLD, FMT_NEW)
    rep("FORCE = None  # local testing only", "_TABLE_OLD = dict(_TABLE)  # r2a_frozen's choices (fallback if SL can't run)\nFORCE = None  # local testing only")
    wv = "--wv" in sys.argv
    wv_py = ""
    if wv:
        wcu = open(os.path.join(HERE, "wv.cu")).read()
        assert "'''" not in wcu
        wv_py = WV_PY.replace("QQQ", "'''").replace("@@WV_CU@@", wcu)
        if not lab:  # frozen builds: the kernel and its route only
            wv_py = wv_py[:wv_py.index("@@WVLAB@@")]
        wv_py = wv_py.replace("@@WVLAB@@", "")
        rep(KFN_NEW, KFN_NEW.replace('''    if c[0] == "sl":''', '''    if c[0] == "wv":
        return _run_wv(data, c[1])
    if c[0] == "sl":'''))
        rep('''    if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
        c = _choice0(cfg, pt_shape, no_sl=True)
    return c''', '''    if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
        c = _choice0(cfg, pt_shape, no_sl=True)
    if c[0] == "wv" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv_module() is not None):
        c = _table_choice(cfg, pt_shape, _TABLE_OLD)
        if c is None or c[0] == "wv":
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
    return c''')
    rep("\ndef _init():", TUNE_SL_PY + (LAB_PY if lab else '') + wv_py + "\n\ndef _init():")
    rep(INIT_OLD, INIT_NEW)
    if wv:
        rep('''    if torch.cuda.get_device_capability(dev)[0] >= 9:
        _sl_module()''', '''    if torch.cuda.get_device_capability(dev)[0] >= 9:
        _sl_module()
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _wv_module()  # wgmma on sm_90a; elsewhere the mma.sync emulation (local testing)''')
    if table:
        line = "_TABLE_OLD = dict(_TABLE)  # r2a_frozen's choices (fallback if SL can't run)\n"
        rep(line, line + f"_TABLE.update({table})  # r3 frozen sliding entries\n")
    open(out, "w").write(s)
    print("wrote", out, len(s))


if __name__ == "__main__":
    main()
