"""keell/cand_keell_p3_sow6_v4.py = keell/cand_keell_p3_sow6.py (68f7db0f) + one exact-once patch V4. Deterministic.

  V4  T <= 8: the Triton route kernel _graft_route (top-8 routing, routing weights, local ids, pre-expert RMSNorm of the
      pooled row) is replaced by a CUDA kernel with the SAME launch structure: grid (T, 2), one warp per program
      ((t, 0) norm of pooled row t, (t, 1) routing of token t), programmatic launch (launch_pdl), griddepcontrol.wait then
      launch_dependents (as EARLY = False), same inputs and outputs. Its arithmetic is L2's bit-exact transcription of
      Triton 3.8's sm_90 build of exactly this call (make_p3_sow3.py; route/graft_route_sm90jit.*): ex2.approx /
      div.full sigmoid, top-8 by redux.sync (largest value, lowest expert index among equal values), weight sum
      ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)) + 1e-15, div.full; norm: Triton's per-lane sum-of-squares tree (sm_90), butterfly
      16..1, FFMA(S, 2^-12, 1e-5), rsqrt.approx.ftz, x = bf16(rs * p * bf16(1 + g)). Only the per-round cost changes
      (Triton: argmax + masked-sum warp reductions per pick; here two redux.sync per pick).
      Before the wait the kernel reads only prepare-time constants (router bias; g_preexp lines prefetched to L1).
      The kernel lives in the existing FP32 router module (_ROUTER_FP32_CUDA, built at every prepare): no new nvcc
      invocation. _graft_after_attention takes it only for the exact operand types of the _graft_route call
      (_np_rt_ok); anything else keeps the Triton launch. T = 16 / 32 (_sl_tile_route) and T >= 128 are unchanged.

Usage: python3 -I make_v4.py [--check]
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_common  # noqa: E402
import rt_src  # noqa: E402

PATCHES = [
    # 1) the kernel + launcher, appended to the FP32 router module's CUDA source
    ('''int router_fp32_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  if (m < 1 || m > 8) return -1;
  router_fp32_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
      (const float*)x, (const float*)w, (float*)out, m);
  return (int)cudaGetLastError();
}
"""
_ROUTER_FP32_EXT = None
''',
     '''int router_fp32_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  if (m < 1 || m > 8) return -1;
  router_fp32_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
      (const float*)x, (const float*)w, (float*)out, m);
  return (int)cudaGetLastError();
}
''' + rt_src.V4_KERNEL + '''"""
_ROUTER_FP32_EXT = None
''', 1),
    # 2) its binding
    ('''        cpp = '#include <pybind11/pybind11.h>\\n#include <stdint.h>\\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);'
''',
     '''        cpp = ('#include <pybind11/pybind11.h>\\n#include <stdint.h>\\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);\\n'
               'int np_route_launch(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int64_t);')   # NotPellew V4
''', 1),
    ("""            functions=['router_fp32_launch'],
""",
     """            functions=['router_fp32_launch', 'np_route_launch'],
""", 1),
    # 3) dispatch: T <= 8 split router outputs take the CUDA route kernel
    ('''        else:
            _graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
    elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
''',
     '''        elif _np_rt_ok(T, state, pooled, logits, data):   # NotPellew V4: the same routing in CUDA, same launch structure
            _np_route(T, state, pooled, logits, data, ids, wts, lids, xm)
        else:
            _graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
    elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
''', 1),
    # 4) the guard and the launcher, appended at the end of the file
    ('''def prepare(weights):
    st = _np_gather_parent_prepare(weights)
    st["np_gather"] = torch.zeros((_NP_GATHER_T, HIDDEN), dtype=torch.bfloat16, device=weights["unpooler"].device)
    torch.cuda.synchronize()
    return st
''',
     '''def prepare(weights):
    st = _np_gather_parent_prepare(weights)
    st["np_gather"] = torch.zeros((_NP_GATHER_T, HIDDEN), dtype=torch.bfloat16, device=weights["unpooler"].device)
    torch.cuda.synchronize()
    return st


# ---- NotPellew V4 (glue_v/make_v4.py): the T <= 8 route kernel in CUDA (np_route_launch in the FP32 router module) ----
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


def _np_route(T, state, pooled, logits, data, ids, wts, lids, xm):
    rc = state["router_fp32_ext"].np_route_launch(
        pooled.data_ptr(), logits.data_ptr(), state["bias"].data_ptr(), state["g_preexp"].data_ptr(),
        data["local_start"].data_ptr(), ids.data_ptr(), wts.data_ptr(), lids.data_ptr(), xm.data_ptr(), T,
        torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"np_route launch failed: {rc}")
''', 1),
]
HEADER = [
    "NotPellew p3_sow6_v4 (generator keell/glue_v/make_v4.py, 2026-11-03): parent keell/cand_keell_p3_sow6.py (md5",
    "68f7db0f) + exact-once patch V4: at T <= 8 the Triton _graft_route is replaced by a CUDA kernel with the same grid,",
    "programmatic launch and bit-exact arithmetic (L2's route / norm code), built inside the existing FP32 router module.",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    gen_common.build(PATCHES, HEADER, "cand_keell_p3_sow6_v4.py", check_only=a.check)
