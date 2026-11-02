# okc: problem=muse_bf16_proj
"""Plain PyTorch correctness fixture for the local sm_120 harness smoke test."""
import torch


def prepare(weights):
    torch.backends.cuda.matmul.allow_tf32 = False
    return weights


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    if cfg["layer"] == "router":
        x = x.float()
    return x @ state[cfg["layer"]][:cfg["n"]].T
