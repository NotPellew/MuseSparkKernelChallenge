"""LAB ONLY experiment (rank 1 in ROOFLINE_np2b.md §6): does an L2 prefetch of the next kernel's weights, issued while
DRAM idles under a latency-bound kernel, shorten that next DRAM-bound kernel? lab/v_pf.py = cand_vj_np2b.py (read
only) + a 1-CTA prefetch kernel (`cp.async.bulk.prefetch.L2.global`, 16 KB per instruction) launched on a forked
stream inside the captured graph, joined at the end of the call (nothing crosses calls):
  NP_PF bit 1: after qkv, concurrent with attention: o-proj's sk2 weight stream (all of it, <= 12.6 MB)
  NP_PF bit 2: after the o projection, concurrent with boundary1: the first NP_PF_MB (default 20) MB of the
               pooler's sk2 weight stream, spread evenly over its CTAs' contiguous segments (each CTA streams its own
               segment from the start, so the head of every segment is what is read first)
T <= 32 only (the sk2 paths). NP_PF=0: np2b's code path. Extension names np2pf_.
usage: python3 problems/decode_layer/rebase/lab/make_pf.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
v = (HERE.parent / "cand_vj_np2b.py").read_text().replace('name=f"np2b_', 'name=f"np2pf_')


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


HELP = r'''

# ---- LAB L2-prefetch experiment (lab/make_pf.py): never submitted ----
import os as _pf_os
_PF = int(_pf_os.environ.get("NP_PF", "0"))
_PF_MB = float(_pf_os.environ.get("NP_PF_MB", "20"))
_PF_EXT = None
_PF_SIDE = {}
_PF_FORKED = [False]
_PF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void __launch_bounds__(1024) pf_kernel(const char* base, long long seg, int nseg, long long pre, int chunk) {
  const long long per = (pre + chunk - 1) / chunk;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < per * nseg; i += (long long)gridDim.x * blockDim.x) {
    const long long s = i / per, c = i % per;
    const long long off = c * chunk;
    const int sz = (int)((pre - off) < chunk ? (pre - off) : chunk) & ~15;
    if (sz <= 0) continue;
    const char* p = base + s * seg + off;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(sz) : "memory");
  }
}
void pf(torch::Tensor buf, long long seg, int nseg, long long pre) {
  pf_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)buf.data_ptr(), seg, nseg, pre, 16384);
}
"""


def _pf_ext():
    global _PF_EXT
    if _PF_EXT is None:
        _PF_EXT = load_inline("np2pf_l2prefetch_v1", cpp_sources="void pf(torch::Tensor buf, long long seg, int nseg, long long pre);",
                              cuda_sources=_PF_SRC, functions=["pf"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _PF_EXT


def _pf_cfg(name):
    for c in bfp_SK2_CONFIGS:
        if c[0] == name:
            return c
    return None


def _pf_launch(state, layer, T, budget_mb):
    """fork a side stream off the current one, prefetch the head of every CTA segment of layer's sk2 weight stream"""
    b = state.get("bfp")
    if b is None or T > 32 or "sk2" not in b:
        return
    name = bfp__sk2_name(layer, T) if layer != "pooler_fused" else "pooler"
    if name not in b["sk2"]:
        return
    cfg = _pf_cfg(name)
    buf = b["sk2"][name][1]
    nseg = cfg[2] // cfg[3]
    nbytes = buf.numel() * buf.element_size()
    if nbytes % nseg:
        return
    seg = nbytes // nseg
    pre = min(seg, int(budget_mb * 1e6 / nseg)) // 16 * 16
    cur = torch.cuda.current_stream()
    if cur.device not in _PF_SIDE:
        _PF_SIDE[cur.device] = torch.cuda.Stream(device=cur.device)
    side = _PF_SIDE[cur.device]
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        _pf_ext().pf(buf, seg, nseg, pre)
    _PF_FORKED[0] = True


def _pf_join():
    if not _PF_FORKED[0]:   # join only a fork made in this call (a stale side-stream event would break a capture)
        return
    _PF_FORKED[0] = False
    cur = torch.cuda.current_stream()
    cur.wait_stream(_PF_SIDE[cur.device])


def _after_attention(data, state, o_in, gate, T):'''
v = must(v, "\n\ndef _after_attention(data, state, o_in, gate, T):", HELP)
# bit 1: after the qkv projection (sk2 / v18 / cuBLAS), before attention
v = must(v, '''        try:
            o_in = _decode_attention7(data, state, qkv)''', '''        if _PF & 1:
            _pf_launch(state, "o", T, 64.0)   # LAB: o-proj weights into L2 while attention runs
        try:
            o_in = _decode_attention7(data, state, qkv)''')
# bit 2: after the o projection, before boundary1 (v1 glue path, the frozen pick at every T)
v = must(v, '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        if _PF & 2:   # LAB: the pooler's weights into L2 while boundary1 runs
            _pf_launch(state, "pooler" if T == 32 else "pooler_fused", T, _PF_MB)
        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
v = must(v, "    return out, s2, ids\n\n\n# ---- NotPellew np2b N4", "    if _PF:\n        _pf_join()   # LAB\n    return out, s2, ids\n\n\n# ---- NotPellew np2b N4")
(HERE / "v_pf.py").write_text(v)
print("ok", len(v))
