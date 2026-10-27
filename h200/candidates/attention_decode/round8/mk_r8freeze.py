"""Freeze a round-8 WV8 winner into a submit-candidate file: board problems/attention_decode/cand_r4_frozen_d.py +
a SEPARATE wv8 build (r8/wv8.cu with only the given variants compiled, no PROF/diag instantiations) routed for the given
table keys; every other route, kernel and build of the board is byte-identical.
usage: python dev/r8ad/mk_r8freeze.py <out.py> '<table dict literal>'
  e.g. '{(False, 16, 8, 16, 2, 1): ("wv8", (33, 517)), (False, 32, 8, 16, 2, 1): ("wv8", (16, 517))}'"""
import ast
import hashlib
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
board_p = os.path.join(ROOT, "problems/attention_decode/cand_r4_frozen_d.py")
cu_p = os.path.join(ROOT, "problems/attention_decode/r8/wv8.cu")
out_p, table_s = sys.argv[1], sys.argv[2]
table = ast.literal_eval(table_s)
board = open(board_p).read()
assert hashlib.md5(board.encode()).hexdigest() == "3383937c724891e704eb65d7a881112b", "board file changed"
cu = open(cu_p).read()
assert "'''" not in cu
vars_ = sorted({c[1][1] for c in table.values()})
assert all(not (v & (16 | 32 | 64 | 128 | 256)) and (v & 1) for v in vars_), vars_
# compile only the frozen variants; drop the PROF field's use (nullptr) -- the kernel code is unchanged
m = re.search(r"    WV8_CASE\(1\).*?\n#undef WV8_CASE", cu, re.S)
assert m
cu = cu[:m.start()] + "    " + " ".join(f"WV8_CASE({v})" for v in vars_) + "\n#undef WV8_CASE" + cu[m.end():]
block = '''

# ------------------------------------------------------------------- WV8 (r8): WGMMA full verify, round-8 variants
# r8/wv8.cu = the WV kernel above with variant bits as template parameters: 1 DEFER, 4 LAZY (o/l rescaled only when a
# row max grows by > TAU), 2 FUSE (no pre-kernel), 512 FP8PV (P -> E4M3 as FA3, V^T kept fp8: in-smem byte transpose with keys permuted to the
# wgmma A-fragment order, PV m64n64k32 e4m3), 1024 one more ring stage, 2048/4096 exp2 of 25%/50% of the scores on the
# FMA pipe (degree-3 polynomial, rel err 2e-4). A separate build (ad_wv8_*); only the variants frozen in _TABLE are
# compiled. Used for: ''' + ", ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]} -> s{c[1][0]}/v{c[1][1]}" for k, c in sorted(table.items())) + '''
_WV8_CU = r\'\'\'''' 
block = block.replace("r\\'\\'\\'", "r" + "'''") + cu + "'''" + '''
_WV8_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof);")
_WV8 = {"mod": None, "err": None}


def _wv8_module():
    if _WV8["mod"] is None and _WV8["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WV8_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV8["mod"] = load_inline(name=f"ad_wv8_{tag}", cpp_sources=_WV8_DECL, cuda_sources=_WV8_CU,
                                      functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv8] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV8["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv8] build failed: {_WV8['err']}", flush=True)
    return _WV8["mod"]


def _run_wv8(data, wc):
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)  # FUSE (2): q norm/RoPE/E4M3 and the new K/V rows in the kernel
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv8_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit,
                            qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant,
                            cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                            int(bool(cfg["rope_theta"])), ws)
    return out


'''
src = board
anchor = "\n\n\n\ndef _init():"
assert src.count(anchor) == 1
src = src.replace(anchor, block.rstrip("\n") + "\n" + anchor, 1)
# routing: table entries, fallback, dispatch, fmt, init build
a = "FORCE = None  # local testing only: a choice used for every shape\n"
assert src.count(a) == 1
src = src.replace(a, "_TABLE.update(" + repr(table) + ")  # r8 WV8 entries (full verify)\n" + a, 1)
a = """    if c[0] == "wv" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv_module() is not None):"""
assert src.count(a) == 1
src = src.replace(a, """    if c[0] == "wv8" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv8_module() is not None):
        c = _table_choice(cfg, pt_shape, _TABLE_OLD)
        if c is None or c[0] in ("wv", "wv8"):
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
""" + a, 1)
a = """    if c[0] == "wv":
        return _run_wv(data, c[1])
    if c[0] == "sl":"""
assert src.count(a) == 1
src = src.replace(a, """    if c[0] == "wv":
        return _run_wv(data, c[1])
    if c[0] == "wv8":
        return _run_wv8(data, c[1])
    if c[0] == "sl":""", 1)
a = """    if c[0] == "wv":
        return f"wv/s{c[1][0]}" """
i = src.index('    if c[0] == "wv":\n        return f"wv/s{c[1][0]}"')
src = src[:i] + '    if c[0] == "wv8":\n        return f"wv8/s{c[1][0]}/v{c[1][1]}"\n' + src[i:]
a = """        _wv_module()  # wgmma on sm_90a; elsewhere the mma.sync emulation (local testing)\n"""
assert src.count(a) == 1
src = src.replace(a, a + """        _wv8_module()  # r8 WV8 variants (full verify), same emulation path locally\n""", 1)
open(out_p, "w").write(src)
ast.parse(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines; table {table}; variants {vars_}")
