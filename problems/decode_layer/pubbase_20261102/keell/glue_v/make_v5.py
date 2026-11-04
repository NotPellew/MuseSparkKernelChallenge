"""keell/cand_keell_p3_sow6_v5.py = keell/cand_keell_p3_sow6.py (68f7db0f) + one exact-once patch V5. Deterministic.

  V5  T = 128 only (shape dispatch): the qkv GEMM runs v18's qkvbig kernel (qb_kernel<64,36,128,3,8,539,5>) and the o GEMM
      v18's ol_projection<128,128,4,3,1,1,1> instead of keell's pinned cuBLASLt plans. Both are Nathen Fernandes' v18
      kernels (MIT, NathenFernandes/muse-bf16-proj @ 86aff75e), copied VERBATIM (AST statement slices, source md5s
      asserted below) from our two judge-validated files that already run them:
        - qkvbig: problems/bf16_proj/finalpush_20261102/cand_hyb2.py (c3e90b88; plain-text extract, G3 Sol + Kimi; bf16
          judge 28c58e7c: qkv m128 13.85 vs 15.46 us);
        - ol_projection: problems/decode_layer/stack/stack10/cand_stack10.py (1c7a451e; decode judge b51f1ab5 / 5107ee25,
          in-layer o at T = 128 7.1 / 6.9 us).
      Numerics: both accumulate in FP32 (wgmma f32); qkvbig's 3-CTA cluster split-K exchanges FP32 partials over DSMEM and
      adds them in fixed rank order; one BF16 rounding of the completed value (no BF16 partial is ever reduced, no
      atomics). ol_projection has no split-K and writes plain BF16 [T, 8192] (no norm statistics in its epilogue: no O1).
      Only the routed template instances are built (qkvbig config 0 as cand_hyb2.py; one ol_projection config, v18's /
      stack10's m = 128 config OLAYER_NEARBY_CONFIGS[128]). Both builds start on a CPU thread at the start of prepare
      (overlapping the base builds); after the base prepare each kernel is armed only on an H200 and only after an fp64
      numeric check (normal and 1 %-outlier inputs, probe rows; cand_hyb2.py's bars: rel L2 < 6e-3, probe < 1e-3).
      No timing-based adoption (the in-chain judge spans already decide; a standalone timing cannot see the chain's L2
      state, KB G-2). Hook: _rq_gemm (consulted first by dense() at T > 32 and by kernel_fn's qkv at T = 128 / 256; it
      returned None in p3_sow6, chen_rq = {}): at T = 128 for "qkv" / "o" it returns the v18 result; anything else, or a
      failed / skipped arm, keeps the cuBLASLt plan.

Usage: python3 -I make_v5.py [--check]
"""
import argparse
import ast
import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_common  # noqa: E402

PROB = gen_common.KEELL.parents[2]
HYB2 = PROB / "bf16_proj" / "finalpush_20261102" / "cand_hyb2.py"
HYB2_MD5 = "c3e90b88cc2093a624c62ad3012c1f27"
S10 = PROB / "decode_layer" / "stack" / "stack10" / "cand_stack10.py"
S10_MD5 = "1c7a451ee56156b7d8ca58f37b3cdf97"
HYB2_NAMES = ["tt_v14_qkv_qbig_mma", "tt_v14_qkv_QKVBIG_CUDA", "tt_v14_qkv_build_qkv", "tt_v14_qkv_qbig_pack",
              "tt_v14_qkv_prepare_qbig_candidates", "tt_v14_qkv_run_qbig_candidate", "tt_v14_qkv_EXPERIMENT_CONFIGS",
              "tt_v14_qkv_ENABLED_ROUTES", "tt_v14_qkv_prepare_qkvbig", "tt_v14_qkv_run_qkvbig"]
S10_NAMES = ["OLAYER_CUDA", "OLAYER_CPP", "olayer_source", "build_olayer", "pack_olayer", "OLAYER_PRIMARY_CONFIGS",
             "OLAYER_NEARBY_CONFIGS", "OLAYER_CONFIGS", "prepare_olayer_candidates", "run_olayer_candidate"]


def slices(path, md5, names):
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != md5:
        sys.exit(f"{path.name} md5 mismatch")
    src = raw.decode()
    lines = src.splitlines(keepends=True)
    first = {}
    for node in ast.parse(src).body:
        nm = None
        if isinstance(node, ast.FunctionDef):
            nm = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
        if nm in names and nm not in first:   # the first (v18) definition of each name
            first[nm] = "".join(lines[node.lineno - 1:node.end_lineno])
    missing = [n for n in names if n not in first]
    if missing:
        sys.exit(f"{path.name}: missing {missing}")
    return "\n".join(first[n].rstrip("\n") + "\n" for n in names)


MIT = """# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

GLUE = '''
# ---- NotPellew V5 glue (not v18 text) ----
import threading as _np5_thr
import time as _np5_time

# NotPellew change (as cand_hyb2.py): build only config 0 of v18's qkvbig configs, the one v18 routes at m = 128
tt_v14_qkv_EXPERIMENT_CONFIGS = tt_v14_qkv_EXPERIMENT_CONFIGS[:1]
NP5_T = 128
NP5_OLAYER_CFG = OLAYER_NEARBY_CONFIGS[NP5_T]   # (128, 128, 4, 3, 1, 1): the config v18 / stack10 run for o at m = 128
NP5_JOIN_S = 230.0    # prepare seconds after which V5 stops waiting for its two builds (the cuBLASLt plans stay)
NP5_ENABLED = True
NP5_K = {"qkv": 8192, "o": 1024}


def _np5_arm(dev):
    return (NP5_ENABLED and torch.cuda.get_device_capability(dev) == (9, 0)
            and "H200" in torch.cuda.get_device_name(dev))


def _np5_build():
    """nvcc only (CPU): the two routed instances; the later calls in _np5_adopt load the cached builds"""
    tt_v14_qkv_build_qkv(tt_v14_qkv_EXPERIMENT_CONFIGS)
    build_olayer([NP5_OLAYER_CFG])


def _np5_x(m, k, gen, dev, outliers):
    x = torch.randn((m, k), generator=gen, device=dev)
    if outliers:
        x[:, torch.randperm(k, generator=gen, device=dev)[:k // 100]] *= 30
    for j, r in enumerate(sorted({0, m - 1})):
        x[r] = 0
        x[r, (r * 977 + 31 * j + 5) % k] = 64.0 if j == 0 else -32.0
    return x.to(torch.bfloat16)


def _np5_numeric_ok(name, fn, w, gen, dev):
    """fp64 reference on normal and 1 %-outlier inputs with probe rows (cand_hyb2.py's _hq_numeric_ok bars)"""
    n, k = w.shape
    w64 = w.double()
    for outliers in (False, True):
        x = _np5_x(NP5_T, k, gen, dev, outliers)
        out = fn(x)
        if out is None or tuple(out.shape) != (NP5_T, n) or out.dtype != torch.bfloat16:
            print(f"[np5] {name}: bad output", flush=True)
            return False
        ref = x.double() @ w64.T
        o = out.double()
        err = float((o - ref).norm() / ref.norm())
        rows = sorted({0, NP5_T - 1})
        pr = float(((o[rows] - ref[rows]).norm(dim=1) / ref[rows].norm(dim=1)).max())
        print(f"[np5] {name} T={NP5_T} outliers={int(outliers)} rel {err:.2e} probe {pr:.2e}", flush=True)
        if not (err < 6e-3 and pr < 1e-3):
            return False
    return True


def _np5_adopt(weights, st):
    dev = weights["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(6061)
    runs = {}
    wq = weights["qkv_gate"]
    sq = tt_v14_qkv_prepare_qkvbig({"qkv_gate": wq})   # builds (cached), H200 check, warm launch at m = 128
    if sq.get("routes", {}).get(NP5_T) is not None:
        fq = lambda x: tt_v14_qkv_run_qkvbig(x, "qkv_gate", 2304, sq)   # noqa: E731
        if _np5_numeric_ok("qkv", fq, wq, gen, dev):
            runs["qkv"] = fq
    wo = weights["o"]
    if tuple(wo.shape) == (8192, 1024) and wo.dtype == torch.bfloat16:
        so = prepare_olayer_candidates({"o": wo}, [NP5_OLAYER_CFG])   # build (cached) + the packed weight copy
        run_olayer_candidate(torch.zeros((NP5_T, 1024), dtype=torch.bfloat16, device=dev), so, 0)
        fo = lambda x: run_olayer_candidate(x, so, 0)   # noqa: E731
        if _np5_numeric_ok("o", fo, wo, gen, dev):
            runs["o"] = fo
    torch.cuda.synchronize()
    st["np5"] = runs


_np5_parent_prepare = prepare


def prepare(weights):
    t0 = _np5_time.time()
    warm = None
    if _np5_arm(weights["qkv_gate"].device):
        def _bg():
            try:
                _np5_build()
            except Exception as ex:  # noqa: BLE001
                print(f"[np5] build failed: {ex!r}"[:200], flush=True)

        warm = _np5_thr.Thread(target=_bg, daemon=True)
        warm.start()
    st = _np5_parent_prepare(weights)
    st["np5"] = {}
    if warm is not None:
        warm.join(timeout=max(0.0, NP5_JOIN_S - (_np5_time.time() - t0)))
        if warm.is_alive():
            print(f"[np5] builds not done at {_np5_time.time() - t0:.0f}s: cuBLASLt plans stay", flush=True)
        else:
            try:
                _np5_adopt(weights, st)
            except BaseException as ex:  # noqa: BLE001  (any failure leaves the parent's routes)
                st["np5"] = {}
                print(f"[np5] adopt failed: {ex!r}"[:200], flush=True)
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
    print(f"[np5] T={NP5_T} v18 routes {sorted(st['np5'])} at {_np5_time.time() - t0:.0f}s", flush=True)
    return st


_np5_prior_rq_gemm = _rq_gemm


def _rq_gemm(state, name, x, T):
    if T == NP5_T and state is not None:
        run = state.get("np5", {}).get(name)
        if (run is not None and x.dim() == 2 and tuple(x.shape) == (T, NP5_K[name]) and x.is_cuda
                and x.dtype == torch.bfloat16):
            x = x.contiguous()
            if x.data_ptr() % 16 == 0:
                out = run(x)
                if out is not None:
                    return out
    return _np5_prior_rq_gemm(state, name, x, T)
'''


def block():
    hdr = ("\n\n# ======================================================================================================================\n"
           "# NotPellew V5 (keell/glue_v/make_v5.py, 2026-11-03): T = 128 qkv / o GEMMs on two kernels of Nathen Fernandes' v18,\n"
           "# NathenFernandes/muse-bf16-proj (https://github.com/NathenFernandes/muse-bf16-proj), branch solution, commit\n"
           "# 86aff75e6aca72511bf9b41b6dc190bf1e763373, file submission.py, licensed under the MIT License (notice below).\n"
           "# The statements between the BEGIN and END lines are copied VERBATIM (first definition of each name, in this order):\n"
           "#   tt_v14_qkv_* (qkvbig) from our cand_hyb2.py (bf16 board, plain-text extract of v18, md5 c3e90b88);\n"
           "#   OLAYER_* / ol_projection from our cand_stack10.py (decode board, np2b N4 copy of v18, md5 1c7a451e).\n"
           "# Everything after END is NotPellew glue.\n#\n" + MIT +
           "# ======================================================================================================================\n"
           "# >>>>>>>>>> BEGIN v18 extract (verbatim) >>>>>>>>>>\n"
           "import hashlib   # (the extracted text uses the bare module name)\n\n")
    body = slices(HYB2, HYB2_MD5, HYB2_NAMES) + "\n" + slices(S10, S10_MD5, S10_NAMES)
    return hdr + body + "# <<<<<<<<<< END v18 extract <<<<<<<<<<\n" + GLUE


ANCHOR = '''def prepare(weights):
    st = _np_gather_parent_prepare(weights)
    st["np_gather"] = torch.zeros((_NP_GATHER_T, HIDDEN), dtype=torch.bfloat16, device=weights["unpooler"].device)
    torch.cuda.synchronize()
    return st
'''

HEADER = [
    "NotPellew p3_sow6_v5 (generator keell/glue_v/make_v5.py, 2026-11-03): parent keell/cand_keell_p3_sow6.py (md5",
    "68f7db0f) + exact-once patch V5: at T = 128 the qkv and o GEMMs run Nathen Fernandes' v18 kernels (MIT, notice in",
    "the V5 section at the end; qkvbig as in our cand_hyb2.py, ol_projection as in our cand_stack10.py) instead of the",
    "cuBLASLt plans; FP32 accumulation, one BF16 rounding, shape-only dispatch, fp64-checked in prepare.",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    gen_common.build([(ANCHOR, ANCHOR + block(), 1)], HEADER, "cand_keell_p3_sow6_v5.py", check_only=a.check)
