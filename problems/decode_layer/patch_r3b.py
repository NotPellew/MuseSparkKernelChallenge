"""patch_r3b.py <in.py> <out.py>: add the cluster-boundary kernels (attention boundary, pre-expert RMSNorm, FFN
boundary; plan key cbnd = (attn, rownorm, ffn) flags, T <= 256) to an r3 file (cand_r3a.py or a freeze_r3.py output)
and a TUNE3B in-prepare A/B of them against the file's own plans. Sources: /tmp/r3/bnd_src.py, /tmp/r3/bnd_py.py
(kept next to this script as patch_r3b_src/)."""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(here, "patch_r3b_src")
inp, outp = sys.argv[1:3]
s = open(inp).read()
bnd_src = open(os.path.join(src_dir, "bnd_src.py")).read()
bnd_py = open(os.path.join(src_dir, "bnd_py.py")).read()
tune = open(os.path.join(src_dir, "tune3b.py")).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:100])
    s = s.replace(a, b)


# 1. CUDA source joins the lsk module (one load_inline)
rep('''_LSK_CPP = """''', bnd_src + '''_LSK_SRC = _LSK_SRC + _BND_SRC
_LSK_CPP = _BND_CPP + """''')
rep('''functions=["lsk_launch"],''', '''functions=["lsk_launch", "bnd_attn", "bnd_ffn", "bnd_rownorm"],''')
rep('''def _lsk_pack(w):''', bnd_py.lstrip("\n") + '''def _lsk_pack(w):''')
# 2. layer call sites
rep('''        h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        _attn_boundary_kernel[(T,)](a, data["stream"], s1, h, state["alpha1"], state["beta1"], state["w_pre_ffn"],
                                    POST_NORM_EPS, RMS_EPS, H=HIDDEN, USE_PDL=pdl, num_warps=16, launch_pdl=pdl)''',
'''        h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        if not (_cb(plan, 0, T) and _bnd_attn_run(state, a, data["stream"], s1, h, pdl and _cbpdl(plan))):
            _attn_boundary_kernel[(T,)](a, data["stream"], s1, h, state["alpha1"], state["beta1"], state["w_pre_ffn"],
                                        POST_NORM_EPS, RMS_EPS, H=HIDDEN, USE_PDL=pdl, num_warps=16, launch_pdl=pdl)''')
rep('''    _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                           launch_pdl=pdl)''',
'''    if not (_cb(plan, 1, T) and _bnd_rownorm_run(state, p, xm, pdl and _cbpdl(plan))):
        _row_norm_kernel[(T,)](p, state["w_pre_expert"], xm, RMS_EPS, H=D_EXPERT, USE_PDL=pdl, num_warps=8,
                               launch_pdl=pdl)''')
rep('''    _ffn_boundary_kernel[(T,)](f, f.stride(0), s1, hidden, s2, state["w_post_ffn"], state["alpha2"],
                               state["beta2"], state["w_next"], POST_NORM_EPS, RMS_EPS, state["mom"],
                               NCOLS=UNPOOL_SLICE if sliced else HIDDEN, H=HIDDEN, USE_PDL=pdl, ZERO_MOM=fb,
                               num_warps=16, launch_pdl=pdl)''',
'''    if fb or not (_cb(plan, 2, T) and _bnd_ffn_run(state, f, UNPOOL_SLICE if sliced else HIDDEN, s1, hidden, s2, pdl and _cbpdl(plan))):
        _ffn_boundary_kernel[(T,)](f, f.stride(0), s1, hidden, s2, state["w_post_ffn"], state["alpha2"],
                                   state["beta2"], state["w_next"], POST_NORM_EPS, RMS_EPS, state["mom"],
                                   NCOLS=UNPOOL_SLICE if sliced else HIDDEN, H=HIDDEN, USE_PDL=pdl, ZERO_MOM=fb,
                                   num_warps=16, launch_pdl=pdl)''')
# 3. fallback chain drops cbnd with lsk
rep('''    return {k: (v[2] if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk" else v) for k, v in plan.items()}''',
'''    out = {k: (v[2] if isinstance(v, tuple) and len(v) == 3 and v[0] == "lsk" else v) for k, v in plan.items()}
    out.pop("cbnd", None)
    return out''')
rep('''h128={p.get('h128_s', 0)}{p.get('h128_f', 0)}")''',
    '''h128={p.get('h128_s', 0)}{p.get('h128_f', 0)} cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))}")''')
# 4. TUNE3B sweep (reuses the TUNE3 measurement loop)
rep('''# ============================================================================ API\n''', tune + '''# ============================================================================ API\n''')
rep('''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:''', '''    if TUNE3B and _bnd_mod(state) is not None and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE3_FORCE_LOCAL):
        plans0 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune3b(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune3b] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0
        if not TUNE3B_ADOPT:  # lab mode: measure and print only; kernel_fn keeps the file's frozen plans
            state["plans"] = plans0
    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:''')
rep('''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).''',
'''Round 3b (patch_r3b.py): the attention boundary, pre-expert RMSNorm and FFN boundary as CUDA kernels with a cluster
of 8 CTAs per token (DSMEM row sums, PDL; plan key cbnd); TUNE3B A/Bs them in-layer against the file's plans.

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).''')
open(outp, "w").write(s)
print("ok", outp)
