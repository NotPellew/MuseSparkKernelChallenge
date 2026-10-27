"""Local-only mocks of the judge image's libraries (flashinfer, sglang kernels, deep_gemm), so the H200-only
code paths of a candidate run on this box. Never imported by a submission. Import before loading a candidate."""
import sys
import types

import torch


def _mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, m)
    return m


def install():
    fi = _mod("flashinfer")
    fig = _mod("flashinfer.gemm")
    gb = _mod("flashinfer.gemm.gemm_base")

    class _Runner:
        def _get_algos(self, inputs):
            return (torch.zeros(64 * 3, dtype=torch.uint8), 3)

        def forward(self, inputs, tactic=-1, **kw):
            a, b, bias, _, out, ws = inputs
            if tactic == 2:  # one "algo" with a broken result to exercise the BAD path
                out.zero_()
                return out
            r = a @ b
            if bias is not None:
                r = r + bias
            out.copy_(r)
            return out

    gb.get_mm_bf16_cublaslt_module = lambda: types.SimpleNamespace(cublaslt_bf16_gemm_runner=_Runner)
    gb._get_cache_buf = lambda name, size, dev: torch.empty(size, dtype=torch.uint8, device=dev)
    gb.DEFAULT_WORKSPACE_SIZE = 32 * 2**20

    def tinygemm_bf16(x, w, out, bias=None, use_pdl=False):
        out.copy_(x @ w.T)

    fig.tinygemm_bf16 = tinygemm_bf16
    fig.gemm_base = gb

    def mm_bf16(a, b, bias=None, pdl=False, out=None, out_dtype=torch.bfloat16, backend="cudnn"):
        r = a @ b
        if out is None:
            return r
        out.copy_(r)
        return out

    fi.mm_bf16 = mm_bf16
    fi.gemm = fig

    _mod("sglang")
    _mod("sglang.kernels")
    _mod("sglang.kernels.ops")
    _mod("sglang.kernels.ops.gemm")
    gv = _mod("sglang.kernels.ops.gemm.hopper_bf16_gemv")
    gv.hopper_bf16_gemv = lambda x, w: x @ w.T
    _mod("sglang.kernels.ops.muse_spark_v12")
    rg = _mod("sglang.kernels.ops.muse_spark_v12.router_gemm")
    rg.router_gemm = lambda x, w, out=None: x @ w

    dg = _mod("deep_gemm")

    def bf16_gemm_nt(a, b, d, c=None, compiled_dims="nk"):
        d.copy_(a @ b.T)

    dg.bf16_gemm_nt = bf16_gemm_nt
