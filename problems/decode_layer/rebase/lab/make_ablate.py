"""Phase-0 ablation variant of np2b (LAB ONLY, timing only, never submitted): lab/v_abl.py.

Question: how much chain time would fusing a glue kernel away actually save, given PDL already overlaps its launch
with the neighbours? The excess model (incr - memory floor) is an upper bound.

v_abl.py = cand_vj_np2b.py (read only) with the three glue kernels (_boundary1, _route / _route_split, _boundary2)
taking a device flag: after their PDL wait they do their work only while the flag is 0. The driver
(fusion_driver.py with NP_ABL set) captures and replays each graph normally first (flag 0: every buffer gets its
correct value), then sets the flag to 1 and times the replays: the inputs are identical every replay, so the skipped
kernels' outputs (s1, h, ids, wts, lids, xm, s2, out) already hold exactly the values they would write, and every
downstream kernel does exactly the same work. The kernel launch and its PDL wait stay; only its critical path goes.
NP_ABL bitmask: 1 = boundary1, 2 = routing, 4 = boundary2 (unset / 0 = np2b's code path, flag ignored).
Extension names np2abl_ (separate builds).

usage: python3 problems/decode_layer/rebase/lab/make_ablate.py
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
src = (HERE.parent / "cand_vj_np2b.py").read_text()


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


def gate_body(s, sig_old, sig_new, wait_line):
    """Indent the kernel body after `wait_line` (inside the USE_PDL if) under `if tl.load(SKIP) == 0:` when ABL."""
    i = s.index(sig_old)
    j = s.index(wait_line, i) + len(wait_line)
    k = s.index("\n\n\n", j)
    body = s[j:k]
    lines = body.split("\n")
    new = "\n    if (not ABL) or (tl.load(SKIP) == 0):   # LAB ablation: skip the work after a correct first replay" + \
          "\n".join("    " + ln if ln.strip() else ln for ln in lines)
    s = s[:j] + new + s[k:]
    return s.replace(sig_old, sig_new, 1)


v = src.replace('name=f"np2b_', 'name=f"np2abl_')
v = gate_body(v, "def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False):",
              "def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False, "
              "SKIP=None, ABL: tl.constexpr = False):",
              "        tl.extra.cuda.gdc_wait()   # P (the o-projection) is the producer's output")
v = gate_body(v, "def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, "
                 "USE_PDL: tl.constexpr = False):",
              "def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, "
              "USE_PDL: tl.constexpr = False, SKIP=None, ABL: tl.constexpr = False):",
              "        tl.extra.cuda.gdc_wait()   # P (pooler + router) is the producer's output")
v = gate_body(v, "def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, "
                 "USE_PDL: tl.constexpr = False):",
              "def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, "
              "USE_PDL: tl.constexpr = False, SKIP=None, ABL: tl.constexpr = False):",
              "        tl.extra.cuda.gdc_wait()   # pooled / logits are the producer's output")
v = gate_body(v, "def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,\n"
                 "               USE_PDL: tl.constexpr = False):",
              "def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,\n"
              "               USE_PDL: tl.constexpr = False, SKIP=None, ABL: tl.constexpr = False):",
              "        tl.extra.cuda.gdc_wait()   # P (the unpooler) is the producer's output")
# call sites
v = must(v, '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), SKIP=_abl_flag(dev), ABL=bool(_ABL & 1))''')
v = must(v, '''        _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                           data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''        _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                           data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                           SKIP=_abl_flag(dev), ABL=bool(_ABL & 2))''')
v = must(v, '''        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
         '''        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), SKIP=_abl_flag(dev), ABL=bool(_ABL & 4))''')
# the _route (non-split) call site
i = v.index("        _route[(T,)](")
j = v.index(")\n", v.index("launch_pdl=_pdl(T)", i)) if "launch_pdl=_pdl(T)" in v[i:i + 600] else None
seg_end = v.index("\n", v.index("USE_PDL=", i))
call = v[i:seg_end]
if not call.rstrip().endswith(")"):
    sys.exit("unexpected _route call site: " + call)
v = v[:i] + call.rstrip()[:-1] + ", SKIP=_abl_flag(dev), ABL=bool(_ABL & 2))" + v[seg_end:]
# routing ablation: its outputs must survive across replays (graph-pool memory may be reused by later temporaries)
v = must(v, "    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)\n",
         "    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)\n"
         "    if (_ABL | _ABL_RM) & 2:   # LAB: persistent per-input buffers so a skipped routing kernel leaves its last outputs\n"
         "        ids, lids, wts, xm = _abl_route_bufs(data, T, dev)\n")
# removal mode (NP_ABL_RM): the glue kernel is not launched at all in the timed graph; its outputs live in
# persistent per-input buffers that a normal graph (captured first, _ABL_ON[0] True) filled
v = must(v, "    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n",
         "    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n"
         "    if _ABL_RM & 1:\n"
         "        s1, h = _abl_bufs(data, \"b1\", T, dev, ((T, HIDDEN), torch.float32), ((T, HIDDEN), torch.bfloat16))\n")
v = must(v, "    s2 = torch.empty((T, HIDDEN), **f32)\n    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n",
         "    s2 = torch.empty((T, HIDDEN), **f32)\n    out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n"
         "    if _ABL_RM & 4:\n"
         "        s2, out = _abl_bufs(data, \"b2\", T, dev, ((T, HIDDEN), torch.float32), ((T, HIDDEN), torch.bfloat16))\n")
for kname, bit in (("_boundary1", 1), ("_route_split", 2), ("_route", 2), ("_boundary2", 4)):
    v = must(v, f"        {kname}[(T,)](", f"        if not (_ABL_RM & {bit}) or _ABL_ON[0]:   # LAB removal mode\n"
                                          f"          {kname}[(T,)](")
helpers = '''

# ---- LAB ablation (lab/make_ablate.py): never submitted ----
import os as _abl_os
_ABL = int(_abl_os.environ.get("NP_ABL", "0"))
_ABL_RM = int(_abl_os.environ.get("NP_ABL_RM", "0"))
_ABL_ON = [True]


def _abl_bufs(data, tag, T, dev, *specs):
    key = (tag, T, data["stream"].data_ptr())
    if key not in _ABL_BUFS:
        _ABL_BUFS[key] = tuple(torch.empty(shp, device=dev, dtype=dt) for shp, dt in specs)
    return _ABL_BUFS[key]
_ABL_FLAG = {}
_ABL_BUFS = {}


def _abl_flag(dev):
    if dev not in _ABL_FLAG:
        _ABL_FLAG[dev] = torch.zeros(1, dtype=torch.int32, device=dev)
    return _ABL_FLAG[dev]


def _abl_route_bufs(data, T, dev):
    key = (T, data["stream"].data_ptr())   # every call site passes the input stream
    if key not in _ABL_BUFS:
        _ABL_BUFS[key] = (torch.empty((T, 8), device=dev, dtype=torch.int32),
                          torch.empty((T, 8), device=dev, dtype=torch.int32),
                          torch.empty((T, 8), device=dev, dtype=torch.float32),
                          torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16))
    return _ABL_BUFS[key]


def _after_attention(data, state, o_in, gate, T):'''
v = must(v, "\n\ndef _after_attention(data, state, o_in, gate, T):", helpers)
(HERE / "v_abl.py").write_text(v)
print("ok", len(v))
