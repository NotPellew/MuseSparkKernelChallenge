"""keell/cand_keell_p3_sow6_v4b.py = keell/cand_keell_p3_sow6.py (68f7db0f) + one exact-once patch V4b. Deterministic.

  V4b = V4 (make_v4.py: the Triton _graft_route replaced by a CUDA kernel with the same grid, PDL launch and bit-exact
  arithmetic) with the two G3 fixes of keell/REVIEW_sol_p3sow6_v4.md:
    (1) _np_rt_ok also checks every operand the kernel touches: 16-byte alignment of each operand accessed with 16-byte
        vector loads / stores (pooled, logits, router bias, g_preexp, x), 4-byte alignment of the scalar ones (local_start,
        ids, weights, local ids), and dtype / shape / contiguity / device of the outputs. Misaligned or unexpected
        operands take the Triton _graft_route.
    (2) Scope stated exactly: T = 1..8 (every T from 1 to 8; smooth behaviour for nearby shapes; the local tests cover
        T = 1..8). NP_RT_MAX_T, the code comments, the header and GLUE_VARIANTS.md say "T = 1..8". T = 16 / 32 and
        T >= 128 keep their parent kernels.
  The CUDA kernel and its launcher are V4's (only the comment line naming the scope changes).

Usage: python3 -I make_v4b.py [--check]
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_common  # noqa: E402
import make_v4  # noqa: E402


def sub(text, old, new):
    assert text.count(old) == 1, old[:80]
    return text.replace(old, new)


P = [list(p) for p in make_v4.PATCHES]
assert len(P) == 5
# kernel comment: scope
P[0][1] = sub(P[0][1], "// ---- NotPellew V4 (glue_v/make_v4.py): _graft_route at T <= 8 in CUDA.",
              "// ---- NotPellew V4b (glue_v/make_v4b.py): _graft_route at T = 1..8 in CUDA.")
# binding comment
P[1][1] = sub(P[1][1], "   # NotPellew V4\n", "   # NotPellew V4b\n")
# dispatch: pass every operand to the guard
P[3][1] = sub(P[3][1],
              "        elif _np_rt_ok(T, state, pooled, logits, data):   # NotPellew V4: the same routing in CUDA, same launch structure\n",
              "        elif _np_rt_ok(T, state, pooled, logits, data, ids, wts, lids, xm):   # NotPellew V4b: T = 1..8, the same routing in CUDA\n")
# guard
OLD_GUARD = '''# ---- NotPellew V4 (glue_v/make_v4.py): the T <= 8 route kernel in CUDA (np_route_launch in the FP32 router module) ----
NP_RT_MAX_T = 8   # 0 = always the Triton _graft_route


def _np_rt_ok(T, state, pooled, logits, data):
    """Only for the operand types / shapes / layouts the Triton _graft_route call has at T <= 8 (metadata checks only)."""
    if not (1 <= T <= min(8, NP_RT_MAX_T)):
        return False
    ext = state.get("router_fp32_ext")
    if ext is None or not hasattr(ext, "np_route_launch"):
        return False
    b, g, ls = state.get("bias"), state.get("g_preexp"), data.get("local_start")
    return (b is not None and g is not None and ls is not None
            and pooled.dtype == torch.bfloat16 and tuple(pooled.shape) == (T, D_EXPERT) and pooled.is_contiguous()
            and logits.dtype == torch.float32 and tuple(logits.shape) == (T, N_EXPERTS) and logits.is_contiguous()
            and b.dtype == torch.float32 and b.numel() == N_EXPERTS and b.is_contiguous()
            and g.dtype == torch.bfloat16 and g.numel() == D_EXPERT and g.is_contiguous()
            and ls.dtype == torch.int32 and ls.numel() == 1 and ls.device == pooled.device)
'''
NEW_GUARD = '''# ---- NotPellew V4b (glue_v/make_v4b.py): the route kernel in CUDA at T = 1..8 (np_route_launch in the FP32 router module) ----
NP_RT_MAX_T = 8   # T = 1..8: every T from 1 to NP_RT_MAX_T (8) takes the CUDA route kernel; 0 = always the Triton _graft_route


def _np_rt_ok(T, state, pooled, logits, data, ids, wts, lids, xm):
    """T = 1..8 only, and only for the operand types / shapes / layouts of the Triton _graft_route call (metadata checks
    only). Every operand the kernel reads or writes with 16-byte vector accesses (pooled, x: uint4; logits, router bias:
    float4; g_preexp: uint4) must be 16-byte aligned and the scalar ones (local_start, ids, weights, local ids) 4-byte
    aligned; otherwise the Triton _graft_route runs."""
    if not (1 <= T <= 8 and T <= NP_RT_MAX_T):
        return False
    ext = state.get("router_fp32_ext")
    if ext is None or not hasattr(ext, "np_route_launch"):
        return False
    b, g, ls = state.get("bias"), state.get("g_preexp"), data.get("local_start")
    if b is None or g is None or ls is None:
        return False
    dev = pooled.device
    return (pooled.dtype == torch.bfloat16 and tuple(pooled.shape) == (T, D_EXPERT) and pooled.is_contiguous()
            and logits.dtype == torch.float32 and tuple(logits.shape) == (T, N_EXPERTS) and logits.is_contiguous()
            and b.dtype == torch.float32 and b.numel() == N_EXPERTS and b.is_contiguous()
            and g.dtype == torch.bfloat16 and g.numel() == D_EXPERT and g.is_contiguous()
            and ls.dtype == torch.int32 and ls.numel() == 1
            and xm.dtype == torch.bfloat16 and tuple(xm.shape) == (T, D_EXPERT) and xm.is_contiguous()
            and ids.dtype == torch.int32 and tuple(ids.shape) == (T, 8) and ids.is_contiguous()
            and wts.dtype == torch.float32 and tuple(wts.shape) == (T, 8) and wts.is_contiguous()
            and lids.dtype == torch.int32 and tuple(lids.shape) == (T, 8) and lids.is_contiguous()
            and all(t.device == dev for t in (logits, b, g, ls, xm, ids, wts, lids))
            and all(t.data_ptr() % 16 == 0 for t in (pooled, logits, b, g, xm))
            and all(t.data_ptr() % 4 == 0 for t in (ls, ids, wts, lids)))
'''
P[4][1] = sub(P[4][1], OLD_GUARD, NEW_GUARD)
PATCHES = [tuple(p) for p in P]
HEADER = [
    "NotPellew p3_sow6_v4b (generator keell/glue_v/make_v4b.py, 2026-11-03): parent keell/cand_keell_p3_sow6.py (md5",
    "68f7db0f) + exact-once patch V4b: at T = 1..8 the Triton _graft_route is replaced by a CUDA kernel with the same grid,",
    "programmatic launch and bit-exact arithmetic (L2's route / norm code), built inside the existing FP32 router module;",
    "operands that are not 16-byte (vector) / 4-byte (scalar) aligned, or of another type / shape, keep the Triton route.",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    gen_common.build(PATCHES, HEADER, "cand_keell_p3_sow6_v4b.py", check_only=a.check)
