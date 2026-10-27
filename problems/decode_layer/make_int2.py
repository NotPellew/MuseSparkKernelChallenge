"""Build cand_int2.py = cand_int.py + the MoE track's fused NVFP4 expert kernels (problems/moe_w4a16/
cand_fused.py, snapshot), with every top-level name prefixed _ms_ so nothing collides. Not a submission."""
import io
import os
import re
import sys
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "ms_snapshot_cand_fused.py")  # pinned snapshot of ../moe_w4a16/cand_fused.py
BASE = os.path.join(HERE, "cand_int.py")
OUT = os.path.join(HERE, "cand_int2.py")

ms = open(SRC).read()
a = ms.index('CUDA_SRC = r"""')
b = ms.index("# ----------------------------------------------------------------------------------------------- python driver")
strings_part = ms[a:b]                       # CUDA_SRC, HOST_TMPL, PYBIND, build_source
c = ms.index("\nHD = 4096\n", b) + 1
d = ms.index("\n# --------------------------------------------------------------------------------------------- fallbacks", c)
driver_part = ms[c:d]
code = strings_part + "\n\n" + driver_part

names = set()
for m in re.finditer(r"^(?:def |class )?([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\()", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^for (_[A-Za-z0-9_]+)", code, re.M):
    names.add(m.group(1))
for m in re.finditer(r"^    for (_[A-Za-z0-9_]+)", code, re.M):
    names.add(m.group(1))
names |= {"_gated", "_nw", "_ks", "_rb", "_nt8", "_dss", "_minb", "_ad", "_h", "_b"}
names -= {"t", "i", "o", "c", "s", "q", "w", "e", "h", "m", "b", "a", "lines", "out", "word", "half", "code", "rb"}
names = {n for n in names if n not in ("torch", "triton", "tl", "math", "os", "time", "hashlib")}

# rename identifiers outside string literals only
toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
res = []
for tok in toks:
    if tok.type == tokenize.NAME and tok.string in names:
        tok = tok._replace(string="_ms_" + tok.string.lstrip("_"))
    res.append(tok)
code = tokenize.untokenize(res)
# a few names referenced from other parts of their driver that we do not copy
code = code.replace("_ms_fmt_v", "str")

header = '''

# ============================================================================ fused MoE experts (MS)
# Snapshot of the MoE track's kernels (problems/moe_w4a16/cand_fused.py; its check 71d70249eb764712
# verified 1.229x on the judge): K1 = per-CTA routing + W13 NVFP4 GEMM (mma.sync, lossless repacked
# weights) + SwiGLU, K2 = W2 GEMM, K3 = post-expert norm + weighted sum. Names prefixed _ms_; built with
# load_inline (nvcc) only for the variants the tuned table uses. Chosen per T bucket against Marlin.
import hashlib as _ms_hashlib  # noqa: E402
import os as _ms_os  # noqa: E402

'''
code = code.replace("hashlib.", "_ms_hashlib.").replace("os.environ", "_ms_os.environ").replace(
    "os.path", "_ms_os.path").replace("os.makedirs", "_ms_os.makedirs")

adapter = '''

def _ms_setup(weights):
    """Build the MS kernels for the tuned-table variants, repack this GPU's 32 experts. Returns its
    state, or None (prints why) if anything fails; the layer then keeps Marlin."""
    dev = weights["w13"].device
    t0 = time.time()
    try:
        need = set()
        for k1, c1, k2, c2, pdl in _ms_DEFAULTS.values():
            for k, g in ((k1, 1), (k2, 0)):
                need.add((k[0], k[1], k[2], k[3], k[4], g, k[6], 0, k[5]))
        for g in (1, 0):
            need.add((8, 2, 1, 2, 2, g, 2, 1, 0))
        keep = [v for v in _ms_VARIANTS if v in need]
        _ms_VARIANTS[:] = keep
        _ms_build_ext()
        _ms_num_sms()
        _ms_init_occupancy()
        wd = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        st = {"norm_w": (weights["post_expert_norm"].float() + 1.0).contiguous(),
              "zrow": torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)}
        st.update(_ms_repack(wd, 0, LOCAL_EXPERTS))
        st["sfgen_ids"] = (_ms_vid(8, 2, 1, 2, 2, 1, 1, 0), _ms_vid(8, 2, 1, 2, 2, 0, 1, 0))
        st["table"] = {b: (_ms_vid(*k1[:5], 1, 0, *k1[5:]), c1, _ms_vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl)
                       for b, (k1, c1, k2, c2, pdl) in _ms_DEFAULTS.items()}
        torch.cuda.synchronize()
        print(f"[ms] ready in {time.time() - t0:.1f}s, {len(keep)} variants, sf_fast={st['sf_fast']}", flush=True)
        return st
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        print(f"[ms] unavailable ({type(e).__name__}): {msg[:300]} ... {msg[max(0, i - 200):i + 600]}", flush=True)
        return None


def _ms_moe(xm, lids, tw, st):
    """bf16 [T, 4096]: this GPU's experts' post-normed, weighted sum (local ids 0-31, -1 skipped)."""
    return _ms_fused(xm, lids, tw, st, _ms_pick(st, xm.shape[0]), 0, LOCAL_EXPERTS)
'''

base = open(BASE).read()
marker = "# ============================================================================ launchers"
base = base.replace(marker, header + code + adapter + "\n\n" + marker)

# layer: MS path replaces align + Marlin + silu + post-expert norm
old = """    fuse_align = plan["align"] == "fused" and T <= ALIGN_MAX_T and _HAS_MARLIN and not state.get("force_fallback")"""
new = """    use_ms = plan["moe"] == "ms" and state.get("ms") is not None and T <= 1024
    fuse_align = (plan["align"] == "fused" and T <= ALIGN_MAX_T and _HAS_MARLIN and not use_ms
                  and not state.get("force_fallback"))"""
assert old in base
base = base.replace(old, new)
old = """    # --- experts
    if _HAS_MARLIN and not state.get("force_fallback"):
        y = _experts_marlin(xm, tw, lids, state, (sorted_ids, block_experts, n_padded) if fuse_align else None)
    else:
        y = _experts_fallback(xm, lids, state)
    mo = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _post_expert_kernel[(T,)](y, state["w_post_expert"], tw, lids, mo, POST_NORM_EPS, H=D_EXPERT, K=TOP_K,
                              USE_PDL=pdl, num_warps=8, launch_pdl=pdl)
"""
new = """    # --- experts
    if use_ms:
        y = None
        mo = _ms_moe(xm, lids, tw, state["ms"])
    else:
        if _HAS_MARLIN and not state.get("force_fallback"):
            y = _experts_marlin(xm, tw, lids, state, (sorted_ids, block_experts, n_padded) if fuse_align else None)
        else:
            y = _experts_fallback(xm, lids, state)
        mo = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _post_expert_kernel[(T,)](y, state["w_post_expert"], tw, lids, mo, POST_NORM_EPS, H=D_EXPERT, K=TOP_K,
                                  USE_PDL=pdl, num_warps=8, launch_pdl=pdl)
"""
assert old in base
base = base.replace(old, new)
base = base.replace("""              attn_full="auto", fuse_boundary=False)""", """              attn_full="auto", fuse_boundary=False, moe="ms")""")
base = base.replace("""                 gate_side_full=False, pf=0, attn_sliding="fa3", attn_full="fa3", fuse_boundary=False)""",
                    """                 gate_side_full=False, pf=0, attn_sliding="fa3", attn_full="fa3", fuse_boundary=False,
                 moe="marlin")""")
base = base.replace("""            f"at={p['attn_sliding'][0]}{p['attn_full'][0]} fb={int(p['fuse_boundary'])}")""",
                    """            f"at={p['attn_sliding'][0]}{p['attn_full'][0]} fb={int(p['fuse_boundary'])} moe={p['moe']}")""")
old = """    state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    if torch.cuda.get_device_properties(dev).shared_memory_per_block_optin"""
new = """    state["ms"] = _ms_setup(weights) if MS_ENABLE else None
    state["plans"] = {b: dict(p) for b, p in DEFAULT_PLANS.items()}
    if torch.cuda.get_device_properties(dev).shared_memory_per_block_optin"""
assert old in base
base = base.replace(old, new)
base = base.replace("""SELF_CHECK_LOCAL = False""", """SELF_CHECK_LOCAL = False
MS_ENABLE = True  # build the MoE track's fused expert kernels (A/B'd against Marlin per bucket)""")
# fallback chain: also try Marlin before giving up
old = """    a = dict(plan, align="sglang")"""
new = """    a = dict(plan, align="sglang", moe="marlin")"""
assert old in base
base = base.replace(old, new)
open(OUT, "w").write(base)
print("wrote", OUT, len(base), "bytes;", len(names), "names prefixed")
