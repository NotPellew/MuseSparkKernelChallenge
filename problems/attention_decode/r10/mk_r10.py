"""Round 10: frozen candidate generator over cand_r9_frozen_b.py (check c94d30f8 1.985x).

Changes (no kernel source changed; one new kernel added):
  1. Prepare time: the five load_inline builds (c1, sl, wv, wv8, wv9; ~37-45 s each on the judge, ~195 s) become two:
     M1 = C1 + SL + WV and M2 = WV8 + WV9 + merge_t (sources concatenated unchanged; C1 built for sm_90a instead of
     sm_90, as decode o9i). On success the slots _C1/_SL/_WV (M1) and _WV8/_WV9 (M2) point at the combined module
     and the per-source builders return it; on failure the separate builds run exactly as before.
  2. merge_t (r10/merge_t.cu): WV9 split merge with one warp per row (B*L*2 CTAs, one wave) instead of wv_merge's
     one 256-thread CTA per row (B*L*16 CTAs, 2-4 waves after the main kernel: ~12 / ~22 us of tail at full
     v16 / v32 in the c94d30f8 profile). Used when a wv9 route carries a third element "t" (and nsplit <= 16,
     static split, M2 built); otherwise wv_merge as before.
  3. --routes-t: the fB16L8 / fB32L8 wv9 entries get "t" (decided by the r10 lab).
usage: python r10/mk_r10.py <out.py> [--routes-t] [--table-extra '<python dict literal>']
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AD = os.path.dirname(HERE)
BASE = os.path.join(AD, "cand_r9_frozen_b.py")
BASE_MD5 = "4a8212c5d073138cba5fb2c85060dde5"

out_p = sys.argv[1]
routes_t = "--routes-t" in sys.argv
extra = None
if "--table-extra" in sys.argv:
    extra = sys.argv[sys.argv.index("--table-extra") + 1]
src = open(BASE).read()
assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base changed"
mt_cu = open(os.path.join(HERE, "merge_t.cu")).read()
assert "'''" not in mt_cu


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:200])
    return s.replace(old, new)


# ---- 1 + 2: combined builders and merge_t source, placed before _init
block = r'''# ------------------------------------------------------------------- r10: combined builds + WV9 merge_t
# r10/merge_t.cu: WV9 split merge with one warp per row (B*L*2 CTAs = one wave after the main kernel) instead of
# wv_merge's one 256-thread CTA per row (B*L*16 CTAs, 2-4 waves: ~12 / ~22 us of tail at full v16 / v32 in check
# c94d30f8's profile). Same math and the same PDL contract: only inputs (gate, v_scale) before griddepcontrol.wait,
# ws / wsl by ld.global.cg asm volatile after it. Used by wv9 routes whose config carries "t" (static split, <= 16
# splits); built in M2 below.
_MT_CU = r''' + "'''" + mt_cu + "'''" + r'''
_MT_DECL = ("void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, int64_t B, "
            "int64_t L, int64_t nsplit, int64_t stride_tok, double eps, at::Tensor seq, int64_t window, int64_t tu_bn);")
_M1 = {"mod": None, "err": None}
_M2 = {"mod": None, "err": None}


def _mt_ok():
    """merge_t is available: M2 (WV8 + WV9 + merge_t) built and serving WV9."""
    return _M2["mod"] is not None and _WV9["mod"] is _M2["mod"]


def _m_flags():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    # locally (no sm_90a): the WV / WV8 / WV9 mma.sync emulation flags of their separate builds (C1 / SL ignore them)
    return arch, ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + (
        [] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])


def _m1_module():
    """C1 + SL + WV (sources unchanged) as ONE load_inline extension: one torch-header host compile instead of three
    (~37-45 s each on the judge). C1 is built for sm_90a here (its separate build used sm_90). On success the _C1 /
    _SL / _WV slots point at it (their builders return it); on failure the separate builds run as before."""
    if _M1["mod"] is None and _M1["err"] is None and _C1["mod"] is None and _SL["mod"] is None and _WV["mod"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            if torch.cuda.get_device_capability()[0] < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch, flags = _m_flags()
            cu = _C1_CU + "\n" + _SL_CU + "\n" + _WV_CU
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"ad_m1_{tag}", cpp_sources=_C1_DECL + "\n" + _SL_DECL + "\n" + _WV_DECL,
                              cuda_sources=cu, functions=["c1_launch", "sl_launch", "sl_clusters", "wv_launch"],
                              extra_cuda_cflags=flags, verbose=False)
            _M1["mod"] = _C1["mod"] = _SL["mod"] = _WV["mod"] = mod
            print(f"[m1] C1 + SL + WV built as one module in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _M1["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[m1] combined build failed ({_M1['err']}); separate builds", flush=True)
    return _M1["mod"]


def _m2_module():
    """WV8 + WV9 + merge_t (WV8 / WV9 sources unchanged) as ONE load_inline extension. On success the _WV8 / _WV9
    slots point at it; on failure WV8 and WV9 build separately as before and merge_t is unavailable (wv9 routes then
    use wv_merge)."""
    if _M2["mod"] is None and _M2["err"] is None and _WV8["mod"] is None and _WV9["mod"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            arch, flags = _m_flags()
            cu = _WV8_CU + "\n" + _WV9_CU + "\n" + _MT_CU
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"ad_m2_{tag}", cpp_sources=_WV8_DECL + "\n" + _WV9_DECL + "\n" + _MT_DECL,
                              cuda_sources=cu, functions=["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch"],
                              extra_cuda_cflags=flags, verbose=False)
            _M2["mod"] = _WV8["mod"] = _WV9["mod"] = mod
            print(f"[m2] WV8 + WV9 + merge_t built as one module in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _M2["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[m2] combined build failed ({_M2['err']}); separate builds", flush=True)
    return _M2["mod"]


def _init():
'''
src = rep(src, "\n\ndef _init():\n", "\n\n" + block)

# ---- _init: combined builds first (the per-source builders below then return them)
src = rep(src, '''    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _c1_module()  # build (or load) the CUDA kernels now, never inside a timed or captured call
''', '''    if torch.cuda.get_device_capability(dev) >= (9, 0):
        _m1_module()  # r10: C1 + SL + WV as one build
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _m2_module()  # r10: WV8 + WV9 + merge_t as one build
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _c1_module()  # build (or load) the CUDA kernels now, never inside a timed or captured call
''')

# ---- _run_wv9: merge_t when the route asks for it
src = rep(src, '''def _run_wv9(data, wc):
    ns, c = wc
''', '''def _run_wv9(data, wc):
    ns, c = wc[0], wc[1]
    # r10: "t" = merge_t (warp per row, one wave) after the main kernel instead of wv_merge
    # (static split: <= 16 splits; TU (VAR 32): merge_tu, batch <= 32; its BN is the compiled config's: _cid9 maps
    # BN128 -> BN64 in the local emulation build)
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and data["config"]["batch"] <= 32) or (not (c[4] & 32) and ns <= 16)))
''')
src = rep(src, '''                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                             int(bool(cfg["rope_theta"])), ws, 0)
    return out
''', '''                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                             int(bool(cfg["rope_theta"])), ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out
''')
# label
src = rep(src, '''                f"{'ovl' if c[1][1][3] else 'sync'}{'/f' if c[1][1][4] & 16 else ''}")
''', '''                f"{'ovl' if c[1][1][3] else 'sync'}{'/f' if c[1][1][4] & 16 else ''}"
                f"{'/mt' if len(c[1]) > 2 and c[1][2] == 't' else ''}")
''')

if "--tu-cfgs" in sys.argv:
    # r10: also compile the TU (token-uniform split, VAR 32) configs SYNC / OVL at BN128 (+ their emulation twins)
    src = rep(src, '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 0, 32) \\
  X(128, 4, 2, 1, 32)
''')
    src = rep(src, '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(128, 1, 2, 0, 32) \\
  X(64, 3, 2, 1, 32)
''')
if "--tu-ovl-cfg" in sys.argv:
    # r10-4 lab (67d1cefb): TU OVL is the TU config used (x1.02 / x1.05 vs static + merge_t at full v16 / v32, 1.9-2.8x
    # at mixed spreads); compile only it
    src = rep(src, '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 1, 32)
''')
    src = rep(src, '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(64, 3, 2, 1, 32)
''')
if "--tu-ovl-routes" in sys.argv:
    src = rep(src, '''FORCE = None  # local testing only: a choice used for every shape
''', '''_TABLE.update({(False, 16, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 1, 32), 't')), (False, 32, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 1, 32), 't'))})  # r10: TU OVL + merge_tu
FORCE = None  # local testing only: a choice used for every shape
''')
if "--tu-routes" in sys.argv:
    src = rep(src, '''FORCE = None  # local testing only: a choice used for every shape
''', '''_TABLE.update({(False, 16, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 0, 32), 't')), (False, 32, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 0, 32), 't'))})  # r10: TU
FORCE = None  # local testing only: a choice used for every shape
''')

if routes_t:
    src = rep(src, '''FORCE = None  # local testing only: a choice used for every shape
''', '''_TABLE.update({(False, 16, 8, 16, 2, 1): ('wv9', (8, (128, 4, 2, 0, 0), 't')), (False, 32, 8, 16, 2, 1): ('wv9', (4, (128, 4, 2, 0, 0), 't'))})  # r10: merge_t
FORCE = None  # local testing only: a choice used for every shape
''')
if "--sliding-wv9" in sys.argv:
    # r10-2 lab (41c942ba): sliding verify B32 on WV9 BN64 OVL s4 + merge_t x1.22 vs SL n7; B24 s5 x1.29, B40 s3 x1.78;
    # B16 tie, B8 / B1 lose -> the scored B32 entry, and untuned sliding verify at 24 <= B <= 40 (s = 128 // B)
    src = rep(src, '''FORCE = None  # local testing only: a choice used for every shape
''', '''_TABLE.update({(True, 32, 8, 16, 2, 1): ('wv9', (4, (64, 6, 2, 1, 0), 't'))})  # r10: sliding verify B32 on WV9
FORCE = None  # local testing only: a choice used for every shape
''')
    # sliding WV9 routes need merge_t (with wv_merge WV9 is 0.69x of SL there): without it, the r8 (SL) route
    src = rep(src, '''    if c[0] == "wv9" and not _wv9_ok(cfg, c[1]):
        c = _table_choice(cfg, pt_shape, _TABLE_R8) or _choice0(cfg, pt_shape)
''', '''    if c[0] == "wv9" and (not _wv9_ok(cfg, c[1]) or (cfg["window"] and len(c[1]) > 2 and not _mt_ok())):
        c = _table_choice(cfg, pt_shape, _TABLE_R8) or _choice0(cfg, pt_shape)
''')
    src = rep(src, '''    if (c is None and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
''', '''    if c is None and FORCE is None and cfg["window"] and cfg["q_len"] > 1 and 24 <= cfg["batch"] <= 40:
        # r10: sliding verify at 24..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t; lab 41c942ba: B24 x1.29,
        # B32 x1.22, B40 x1.78 vs SL); _choice falls back to the SL / r8 routes if WV9 is unusable
        w = ("wv9", (128 // cfg["batch"], (64, 6, 2, 1, 0), "t"))
        if torch.cuda.is_available() and _mt_ok() and _wv9_ok(cfg, w[1]):
            c = w
    if (c is None and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
''')

if "--widen" in sys.argv:
    # r10 labs 41c942ba / 287858ae: WV9 beats FA3 h128 / hyb / wv8 on every full-layer verify shape measured off the
    # scored keys (B 1-40, ctx 50K-120K, q_len 4-7, pages 16/64, kv 1/64); with TU also at mixed spreads
    src = rep(src, '''    if c is None and cfg["q_len"] > 1 and _HAS_FA3:
        # verify outside the table: FA3''', '''    if c is None and FORCE is None and not cfg["window"] and cfg["q_len"] > 1 and torch.cuda.is_available():
        # r10: full-layer verify outside the table on WV9 (labs 41c942ba / 67d1cefb): B1 = the frozen BN64 OVL s132
        # (+ wv_merge; x1.55 / x1.58 vs hyb at ctx 50K / 120K); 2..4 requests = BN128 SYNC, 128 // B static splits
        # (+ wv_merge; x1.49 vs hyb, x1.29 at mixed lengths); 5..32 = TU OVL (132 CTAs share the batch's tiles) +
        # merge_tu (needs M2, else the routes below; x1.33-1.40 vs h128, x1.7-3.9 at mixed lengths)
        b = cfg["batch"]
        w = (("wv9", (132, (64, 6, 2, 1, 0))) if b == 1 else
             ("wv9", (128 // b, (128, 4, 2, 0, 0))) if b <= 4 else
             ("wv9", (132, (128, 4, 2, 1, 32), "t")) if (b <= 32 and _mt_ok()) else None)
        if w is not None and _wv9_ok(cfg, w[1]):
            c = w
    if c is None and cfg["q_len"] > 1 and _HAS_FA3:
        # verify outside the table: FA3''')

if "--pre-r" in sys.argv:
    # stage-B candidate (unmeasured): WV9's pre-kernel with one DRAM trip (r10/pre_r.py)
    pre_r = open(os.path.join(HERE, "pre_r.py")).read()
    src = rep(src, "\n\ndef _init():\n", pre_r + "\n\ndef _init():\n")
    src = rep(src, '''    q8 = qkv if c[4] & 16 else _pre(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns''', '''    q8 = qkv if c[4] & 16 else _pre_r(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns''')

if "--admit" in sys.argv:
    exec(open(os.path.join(HERE, "admit_patch.py")).read())
    src = rep(src, "import math\nimport time\n", "import math\nimport time\n\n_IMPORT_T0 = time.time()  # r10: the prepare-budget clock (see _admit)\n")
    src = rep(src, "\n\ndef _init():\n", ADMIT_BLOCK + "\n\ndef _init():\n")
    src = rep(src, OLD_INIT, NEW_INIT)

if "--sliding16-wv9" in sys.argv:
    # stage-B option (only if the lab-5 result says WV9 s8 + _pre_r beats SL n6/w16 at sliding verify B16): the scored
    # B16 entry and the untuned sliding verify range from 16 requests
    src = rep(src, '''_TABLE.update({(True, 32, 8, 16, 2, 1): ('wv9', (4, (64, 6, 2, 1, 0), 't'))})  # r10: sliding verify B32 on WV9
''', '''_TABLE.update({(True, 32, 8, 16, 2, 1): ('wv9', (4, (64, 6, 2, 1, 0), 't'))})  # r10: sliding verify B32 on WV9
_TABLE.update({(True, 16, 8, 16, 2, 1): ('wv9', (8, (64, 6, 2, 1, 0), 't'))})  # r10 stage B: sliding verify B16 on WV9
''')
    src = rep(src, '''cfg["q_len"] > 1 and 24 <= cfg["batch"] <= 40:''', '''cfg["q_len"] > 1 and 16 <= cfg["batch"] <= 40:''')
    src = rep(src, '''        # r10: sliding verify at 24..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t; lab 41c942ba: B24 x1.29,
        # B32 x1.22, B40 x1.78 vs SL); _choice falls back to the SL / r8 routes if WV9 is unusable''', '''        # r10: sliding verify at 16..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t, _pre_kernel_r; labs
        # 41c942ba / ff0698ab: B16 x1.05-1.08 (q_len 4, page 16 + kv, ctx 3K too), B24 x1.38, B32 x1.29, B40 x1.78 vs SL;
        # B8 x1.02 stays on SL); _choice falls back to the SL / r8 routes if WV9 is unusable''')

if extra:
    src = rep(src, '''FORCE = None  # local testing only: a choice used for every shape
''', f'''_TABLE.update({extra})  # r10 nearby routes
FORCE = None  # local testing only: a choice used for every shape
''')

open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
