#!/usr/bin/env python3
"""V2G T3 diagnostic (report only), in the release image on the local GPU: for every captured bucket from 4,096 to
16,384 tokens (step 512) the shard GEMM (T/8 rows) against the replicated rows and FP64, as gemm_shard_image.py, with
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction at its default (True) and set False. Rank 0's shard.
Prints GEMM_SHARD_PROBE REPORT lines; exit 0."""
import argparse
import json
import sys
from pathlib import Path

import torch


def ordinal(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -32768 - b, b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(7)
    rows = []
    default = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    for name, k, n in (("pooler", 8192, 4096), ("unpooler", 4096, 8192)):
        w = (torch.randn((n, k), generator=gen, device=dev) / k ** 0.5).to(torch.bfloat16)
        wd = w.double()
        x = torch.randn((16384, k), generator=gen, device=dev).to(torch.bfloat16)
        for t in range(4096, 16385, 512):
            c = t // 8
            for rpr in (default, False):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = rpr
                full = bf16_gemm_dispatch(x[:t], w, None)[:c]
                sh = bf16_gemm_dispatch(x[:c].contiguous(), w, None)
                ref = x[:c].double() @ wd.T
                d = (ordinal(sh) - ordinal(full)).abs()
                e_sh, e_fr = (sh.double() - ref).norm().item(), (full.double() - ref).norm().item()
                rows.append({"gemm": name, "T": t, "shard_rows": c, "reduced_precision_reduction": rpr,
                             "differ_rate": float((d > 0).float().mean()), "err_ratio": e_sh / e_fr})
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = default
    for r in rows:
        print("GEMM_SHARD_PROBE REPORT " + json.dumps(r))
    Path(a.out).write_text(json.dumps({"device": torch.cuda.get_device_name(dev), "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
