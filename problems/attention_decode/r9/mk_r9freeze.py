"""Freeze round-9 WV9 winners into a submit-candidate file: board problems/attention_decode/cand_r8_frozen_a.py + a
SEPARATE wv9 build (r9/wv9.cu with only the frozen configs compiled; no diagnostics, no PROF, no XU bench) routed for
the given table keys; every other route, kernel and build of the board is byte-identical. If the wv9 build fails (or
the shape is outside WV9's bounds) the shape takes the board's own route for it (the r8 table entry).
usage: python r9/mk_r9freeze.py <out.py> '<table dict literal>'
  e.g. '{(False, 16, 8, 16, 2, 1): ("wv9", (8, (128, 4, 1, 1, 0)))}'"""
import ast
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AD = os.path.dirname(HERE)
board_p = os.path.join(AD, "cand_r8_frozen_a.py")
cu_p = os.path.join(HERE, os.environ.get("R9_SRC", "wv9.cu"))  # the measured source snapshot
out_p, table_s = sys.argv[1], sys.argv[2]
table = ast.literal_eval(table_s)
board = open(board_p).read()
assert hashlib.md5(board.encode()).hexdigest() == "f465fa9689cd90825446d037fc57ab10", "board file changed"
cu = open(cu_p).read()
assert "'''" not in cu
cfgs = sorted({c[1][1] for c in table.values()})
assert all((c[4] & (1 | 2 | 4 | 8)) == 0 and c[0] in (64, 128) for c in cfgs), cfgs  # no diagnostics / no-fence / PROF in a frozen file
# compile only the frozen configs (sm_90a list); the emulation list (local testing) stays as is
m = re.search(r"#define WV9_CFGS\(X\)        \\\n(.*?)\n\n#ifdef WV_EMU", cu, re.S)
assert m, "WV9_CFGS block not found"
lines = [f"  X({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]})" for c in cfgs]
cu = cu[:m.start()] + "#define WV9_CFGS(X) \\\n" + " \\\n".join(lines) + "\n\n#ifdef WV_EMU" + cu[m.end():]


def emu9(c):  # the 5070 Ti (99 KB smem) cannot hold BN128 x 2+ stages: BN128 SYNC -> 1 stage, BN128 OVL -> BN64 x 3
    bn, st, nld, mode, var = c
    if bn == 128:
        return (128, 1, nld, 0, var) if mode == 0 else (64, 3, nld, mode, var)
    return (64, min(st, 3), nld, mode, var)


ecfgs = sorted({emu9(c) for c in cfgs})
m = re.search(r"#ifdef WV_EMU\n#undef WV9_CFGS\n#define WV9_CFGS\(X\)  \\\n(.*?)\n#endif", cu, re.S)
assert m, "emu list not found"
cu = (cu[:m.start()] + "#ifdef WV_EMU\n#undef WV9_CFGS\n#define WV9_CFGS(X) \\\n"
      + " \\\n".join(f"  X({c[0]}, {c[1]}, {c[2]}, {c[3]}, {c[4]})" for c in ecfgs) + "\n#endif" + cu[m.end():])
# drop the XU microbench and occupancy helpers (lab only)
a = cu.index("// ---------------------------------------------------------------------------------------------- XU microbench")
b = cu.index("}  // namespace wv9")
cu = cu[:a] + cu[b:]
a = cu.index("template <int BN, int ST, int NLD, int MODE, int VAR>\nstatic int wv9_occ_t")
b = cu.index("// config id = BN")
cu = cu[:a] + cu[b:]
a = cu.index("int64_t wv9_occ(int64_t cfgid")
cu = cu[:a].rstrip("\n") + "\n"
block = '''

# ------------------------------------------------------------------- WV9 (r9): warp-specialized FP8 verify kernel
# r9/wv9.cu: one CTA per (split, request), 384 threads, 1 CTA/SM. A loader warp gathers K/V rows (page-table entries
# loaded two tiles ahead, cp.async 16 B, 4 whole 128-byte rows per warp-instruction, cp.async.mbarrier arrive), two
# warps byte-transpose V to fp8 V^T (wv8's FP8PV transpose), two consumer warpgroups (one per kv head, M = 64 rows)
# run QK (wgmma e4m3 SS), the online softmax and PV (wgmma e4m3 RS, P = E4M3 x 2^8 as FA3) over BN-key tiles in an
# mbarrier ring; partials merged by wv_merge (PDL, = wv8's). After the board's hybrid pre-kernel (q -> E4M3, new K/V
# rows into the cache). A separate build (ad_wv9_*); only the frozen configs are compiled. Used for: ''' + ", ".join(
    f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]} -> s{c[1][0]}/{c[1][1]}" for k, c in sorted(table.items())) + '''
_WV9_CU = r''' + "'''" + cu + "'''" + '''
_WV9_DECL = ("void wv9_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof, int64_t nomerge);\\n"
             "std::vector<int64_t> wv9_cfgs();")
_WV9 = {"mod": None, "err": None}


def _wv9_module():
    if _WV9["mod"] is None and _WV9["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU"])
            tag = hashlib.sha1((_WV9_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV9["mod"] = load_inline(name=f"ad_wv9_{tag}", cpp_sources=_WV9_DECL, cuda_sources=_WV9_CU,
                                      functions=["wv9_launch", "wv9_cfgs"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv9] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV9["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv9] build failed: {_WV9['err']}", flush=True)
    return _WV9["mod"]


def _cid9(c):
    bn, st, nld, mode, var = c
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 9:
        # local testing (emulation build, 99 KB smem): BN128 SYNC -> 1 stage, BN128 OVL -> BN64 x 3 stages
        if bn == 128:
            bn, st, mode = (128, 1, 0) if mode == 0 else (64, 3, mode)
        else:
            st = min(st, 3)
    return bn | (st << 8) | (nld << 12) | (mode << 16) | (var << 20)


def _wv9_ok(cfg, wc):
    """WV9 bounds: tp8 head layout, q_len 1..8, power-of-two pages, windows up to 4096, a compiled config."""
    if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 0 <= cfg["window"] <= 4096 and 1 <= cfg["q_len"] <= 8
            and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0 and 1 <= wc[0] <= 192
            and (not (wc[1][4] & 32) or cfg["batch"] <= 32)):  # TU: one warp scans the requests
        return False
    if (wc[1][4] & 512) and wc[0] > 8 and torch.cuda.get_device_capability()[0] != 9:
        return False  # CLM: clusters > 8 are non-portable (Hopper only)
    mod = _wv9_module() if torch.cuda.is_available() else None
    if mod is None:
        return False
    if "cfgs" not in _WV9:
        _WV9["cfgs"] = set(int(x) for x in mod.wv9_cfgs())
    return _cid9(wc[1]) in _WV9["cfgs"]


def _run_wv9(data, wc):
    ns, c = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    # FUSE (16): q norm/RoPE/E4M3 and the new K/V rows in the kernel; else the board's hybrid pre-kernel does them
    q8 = qkv if c[4] & 16 else _pre(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    # TU (32): ns CTAs in total, at most ns + batch partials; CLM (512): merged in the kernel, no workspace
    nslot = 0 if c[4] & 512 else (ns + batch if c[4] & 32 else batch * ns)
    ws = torch.empty((max(nslot, 1) * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((max(nslot, 1) * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv9_module().wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                             data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                             qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                             int(bool(cfg["rope_theta"])), ws, 0)
    return out


'''
src = board
anchor = "\n\n\n\ndef _init():"
assert src.count(anchor) == 1
src = src.replace(anchor, block.rstrip("\n") + "\n" + anchor, 1)
a = "FORCE = None  # local testing only: a choice used for every shape\n"
assert src.count(a) == 1
src = src.replace(a, "_TABLE_R8 = dict(_TABLE)  # the r8 board's routes (fallback for WV9 shapes)\n"
                  + "_TABLE.update(" + repr(table) + ")  # r9 WV9 entries\n" + a, 1)
a = """    if c[0] == "wv8" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv8_module() is not None):"""
assert src.count(a) == 1
src = src.replace(a, """    if c[0] == "wv9" and not _wv9_ok(cfg, c[1]):
        c = _table_choice(cfg, pt_shape, _TABLE_R8) or _choice0(cfg, pt_shape)
        if c[0] == "wv9":
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
        if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
            c = _choice0(cfg, pt_shape, no_sl=True)
""" + a, 1)
a = """    if c[0] == "wv8":
        return _run_wv8(data, c[1])
    if c[0] == "sl":"""
assert src.count(a) == 1
src = src.replace(a, """    if c[0] == "wv8":
        return _run_wv8(data, c[1])
    if c[0] == "wv9":
        return _run_wv9(data, c[1])
    if c[0] == "sl":""", 1)
i = src.index('    if c[0] == "wv8":\n        return f"wv8/s{c[1][0]}/v{c[1][1]}"')
src = src[:i] + ('    if c[0] == "wv9":\n        return (f"wv9/s{c[1][0]}/bn{c[1][1][0]}/st{c[1][1][1]}/ld{c[1][1][2]}/"\n'
                 '                f"{\'ovl\' if c[1][1][3] else \'sync\'}" + "".join("/" + n for b, n in ((16, "f"), (32, "tu"), '
                 '(64, "vtr"), (128, "pexp"), (256, "pp"), (512, "clm"), (1024, "fmask")) if c[1][1][4] & b))\n') + src[i:]
a = """        _wv8_module()  # r8 WV8 variants (full verify), same emulation path locally\n"""
assert src.count(a) == 1
src = src.replace(a, a + """        _wv9_module()  # r9 WV9 (verify), same emulation path locally\n""", 1)
open(out_p, "w").write(src)
ast.parse(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines; table {table}; configs {cfgs}")
