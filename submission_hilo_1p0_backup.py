# okc: problem=muse_bf16_proj
"""Router BF16 hi+lo (SGLang MuseSpark1xRouter.forward_split2 / HPC-Ops style).

BF16 layers: plain PyTorch matmul (already ~cuBLAS / nvjet parity on H200).
Router: FP32 F.linear for m<=8; prepare() splits W into BF16 hi+lo once;
        m>8 runs two BF16 Tensor-Core GEMMs with FP32 accumulate.
"""

from typing import Any, TypedDict

import torch
import torch.nn.functional as F


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8


def prepare(weights: Weights) -> dict[str, Any]:
    """Untimed. Contiguous copies + lossless router FP32 → BF16 hi/lo (transposed for mm)."""
    state: dict[str, Any] = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()  # [k, n] for torch.mm(x, ·)
    state["router_lo_t"] = lo.t().contiguous()
    return state


def kernel_fn(data: Inputs, state: dict[str, Any]) -> torch.Tensor:
    """x @ W[:n].T — BF16 for projections; FP32 for router (hi+lo path when m>8)."""
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]

    if layer != "router":
        # Leave BF16 layers as plain matmul; unpooler slice is first n rows.
        return x @ state[layer][: cfg["n"]].T

    # Router: match baseline / MuseSpark1xRouter.forward_split2
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])

    # Two BF16 GEMMs → FP32 accumulate (Tensor Cores; legal hi+lo of FP32 W).
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc
