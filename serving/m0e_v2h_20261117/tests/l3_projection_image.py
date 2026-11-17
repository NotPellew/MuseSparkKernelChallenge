#!/usr/bin/env python3
"""Real upstream column GEMMs on one GPU, synthetic weights, plus graph capture.

gemm_ag is called with only its multicast collective replaced by a concatenation
of all eight actual local GEMMs. No eight-rank or H200 result is claimed. Bounds
are v2g T3's unchanged bounds, including the existing near-zero exclusion.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def ordinal(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -32768 - b, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import sglang.srt.layers.communication.muse_spark_gemm_ag as ag
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    torch.set_num_threads(4)
    dev = torch.device("cuda", 0)
    gen = torch.Generator(device=dev).manual_seed(20261117)
    comm = SimpleNamespace(world_size=8, rank=0)
    records = []
    original = ag.all_gather
    parts = []

    def standin(c, local, out, b, extra):
        assert local.dtype == torch.bfloat16 and b is None and extra is None
        parts[c.rank] = local
        out.copy_(torch.cat(parts, dim=1))
        return out

    def column(x, weight):
        nonlocal parts
        parts = []
        for rank in range(8):
            comm.rank = rank
            parts.append(ag.gemm_local(comm, x, weight))
        # Run the actual gemm_ag wrapper too. Only peer transport is replaced.
        return ag.gemm_ag(comm, x, weight)

    ag.all_gather = standin
    try:
        for name, k, n in [("pooler", 8192, 4096), ("unpooler", 4096, 8192)]:
            w = (torch.randn((n, k), device=dev, generator=gen) / k**0.5).to(torch.bfloat16)
            wd = w.double()
            for m in [1, 7, 8, 9, 16, 31, 32, 64, 128, 255, 256, 511, 512]:
                x = torch.randn((m, k), device=dev, generator=gen).to(torch.bfloat16)
                full = bf16_gemm_dispatch(x, w, None)
                got = column(x, w)
                ref = x.double() @ wd.T
                delta = (ordinal(got) - ordinal(full)).abs()
                tiny = ref.abs() < 1e-3 * ref.square().mean(1, keepdim=True).sqrt()
                e_full = (full.double() - ref).norm().item()
                e_col = (got.double() - ref).norm().item()
                ratio = e_col / e_full if e_full else (0.0 if e_col == 0 else float("inf"))
                rec = dict(name=name, m=m, differ=int((delta > 0).sum()), elements=delta.numel(),
                           over_1ulp=int(((delta > 1) & ~tiny).sum()), max_ulp=int(delta.max()), ratio=ratio)
                rec["pass"] = rec["over_1ulp"] == 0 and rec["differ"] <= 0.01 * rec["elements"] and ratio <= 1.25
                records.append(rec)
                print(json.dumps(rec), flush=True)
            # Capture actual column GEMMs and replace only the unavailable transport.
            for m in [8, 32, 128, 256]:
                x = torch.randn((m, k), device=dev, generator=gen).to(torch.bfloat16)
                expected = column(x, w)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = column(x, w)
                for _ in range(6):
                    x.copy_(torch.randn(x.shape, device=dev, generator=gen).to(torch.bfloat16))
                    expected = column(x, w)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(captured, expected), (name, m, "graph replay")
            del wd, w
            torch.cuda.empty_cache()
    finally:
        ag.all_gather = original
    result = {"device": torch.cuda.get_device_name(dev), "cases": records,
              "graph_cases": 8, "transport": "single-GPU concatenation stand-in", "pass": all(r["pass"] for r in records)}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    assert result["pass"], "column GEMM exceeded unchanged v2g numerical bounds"
    print("L3_PROJECTION_IMAGE 3/3 OK: column GEMMs, BF16 wrapper, graph replays; transport untested")


if __name__ == "__main__":
    main()
