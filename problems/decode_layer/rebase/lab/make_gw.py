"""LAB: glue-kernel warp counts (ROOFLINE §14: the routing kernel's 8 block-wide argmax rounds and the boundaries' two
block reductions over 8192 values may be latency-bound on cross-warp barriers). lab/v_gw.py = cand_vj_np2c.py with
num_warps read from env NP_GW_ROUTE (default 8: _route_split / _route), NP_GW_B1 / NP_GW_B2 (default 16: _boundary1 /
_boundary2). Extension names np2gw_. usage: python3 problems/decode_layer/rebase/lab/make_gw.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
v = (HERE.parent / "cand_vj_np2c.py").read_text().replace('name=f"np2c_', 'name=f"np2gw_')


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


v = must(v, "def _after_attention(data, state, o_in, gate, T):",
         "import os as _gw_os\n_GW_R = int(_gw_os.environ.get('NP_GW_ROUTE', '8'))\n_GW_B1 = int(_gw_os.environ.get('NP_GW_B1', '16'))\n"
         "_GW_B2 = int(_gw_os.environ.get('NP_GW_B2', '16'))\n\n\ndef _after_attention(data, state, o_in, gate, T):")
v = must(v, '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=_GW_B1, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
v = must(v, '''data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=_GW_R, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
v = must(v, '''                     PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''                     PERMUTED=not (use_marlin or use_ma), num_warps=_GW_R, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
v = must(v, '''                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''                         s2, out, num_warps=_GW_B2, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
(HERE / "v_gw.py").write_text(v)
print("ok")
