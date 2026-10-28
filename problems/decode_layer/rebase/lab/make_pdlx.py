"""LAB ONLY: per-boundary PDL at T > 32 (ROOFLINE_np2b.md §11). lab/v_pdlx.py = cand_vj_np2c.py (read only) where the
PDL decision of three kernel classes also holds above PDL_MAX_T when env NP_PDLX has that bit:
  1 glue: _boundary1 / _route / _boundary2 (trigger at entry, wait before producer data)
  2 MoE: launched with programmatic stream serialization (waits at entry)
  4 Triton split-K GEMMs (_gemm_splitk / _gemm_splitk_ng: the pooler + router at T = 128)
NP_PDLX=0: np2c's behaviour. Extension names np2x_. usage: python3 problems/decode_layer/rebase/lab/make_pdlx.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
v = (HERE.parent / "cand_vj_np2c.py").read_text().replace('name=f"np2c_', 'name=f"np2x_')


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


v = must(v, "def _pdl(T):\n", '''import os as _pdlx_os
_PDLX = int(_pdlx_os.environ.get("NP_PDLX", "0"))


def _pdlx(T, bit):
    """LAB: PDL for this kernel class also above PDL_MAX_T"""
    return _pdl(T) or bool(_PDLX & bit)


def _pdl(T):
''')
# glue kernels
for k in ("_boundary1[(T,)](", "_route_split[(T,)](", "_route[(T,)](", "_boundary2[(T,)]("):
    i = v.index("        " + k)
    j = v.index("launch_pdl=_pdl(T))", i)
    seg = v[i:j + len("launch_pdl=_pdl(T))")]
    v = v[:i] + seg.replace("USE_PDL=_pdl(T), launch_pdl=_pdl(T))", "USE_PDL=_pdlx(T, 1), launch_pdl=_pdlx(T, 1))") + v[j + len("launch_pdl=_pdl(T))"):]
# MoE in _after_attention
v = must(v, "        ext = _moe(T)   # the build their kernel_fn picks for this M, then at most MMAX tokens per launch, as theirs\n"
            "        if MOE_HAS_PDL:\n            ext.okc_set_pdl(1 if _pdl(T) else 0)\n",
         "        ext = _moe(T)   # the build their kernel_fn picks for this M, then at most MMAX tokens per launch, as theirs\n"
            "        if MOE_HAS_PDL:\n            ext.okc_set_pdl(1 if _pdlx(T, 2) else 0)\n")
# Triton split-K GEMMs
v = must(v, "num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))", "num_warps=4, num_stages=4, USE_PDL=_pdlx(T, 4), launch_pdl=_pdlx(T, 4))", 2)
(HERE / "v_pdlx.py").write_text(v)
print("ok", len(v), v.count("_pdlx(T"))
