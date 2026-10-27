#!/usr/bin/env python3
"""Run our MoE kernel (problems/moe_w4a16) on this GPU, at the serving shapes.

    OKC_MEM=12G dev/gpurun serving/.venv-local/bin/python \
        serving/tools/tiny_muse/local_moe_probe.py [--cand ...] [--board]

`--board` selects the file's own DF-off table (`DEFAULTS_BOARD`) and skips the
mkw one-pass engine; the default is the file's full r17/r19 dataflow table.

If this ever hangs before printing `[build] ...`, it is almost certainly torch's
build lock, not a kernel: `load_inline` serialises builds with a `lock` file in
the build directory and `FileBaton.wait()` (torch 2.11) re-checks only that the
file exists, so a build killed mid-way deadlocks every later run. Fix:
`rm -f /tmp/moe_w4a16_*/lock` (or `$TORCH_EXTENSIONS_DIR/*/lock`).

Read-only: it imports the candidate by path (bytecode writing disabled) and
calls its documented API (prepare / kernel_fn) with 32 local experts at hidden
4096 -- the per-GPU EP8 shard shape -- for T = 8 / 32 / 128 / 256, checks the
output against the file's own fp32 torch reference, and times CUDA-graph
replays the way the judge does (cold L2 between replays is not emulated; the
number is for "does it run and roughly where", not for tuning).

Our kernels reach Hopper through wgmma and emulate it with mma.sync off Hopper,
so sm_120 is supported by design; SGLang's Marlin is not installed here.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import torch

sys.dont_write_bytecode = True

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
H, I, E = 4096, 4096, 32  # hidden, moe intermediate, local experts (EP8 shard)
TOPK = 8


def load_cand(path: str):
    # the candidate imports its problem's `nvfp4` helper by bare name
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec = importlib.util.spec_from_file_location("moe_cand", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["moe_cand"] = m
    spec.loader.exec_module(m)
    return m


def weights(dev="cuda", n_experts=E):
    """`n_experts` experts of packed NVFP4, as the checkpoint ships them (one EP8
    shard is 32; a nonzero `--ep-offset` needs two shards so it can repack the
    second at a global offset)."""
    g = torch.Generator(device=dev).manual_seed(7)
    n = n_experts
    w13 = torch.randint(0, 256, (n, 2 * I, H // 2), dtype=torch.uint8, device=dev, generator=g)
    w2 = torch.randint(0, 256, (n, H, I // 2), dtype=torch.uint8, device=dev, generator=g)
    sf = lambda *s: torch.ones(s, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
    return {
        "w13": w13,
        "w2": w2,
        "w13_sf": sf(n, 2 * I, H // 16),
        "w2_sf": sf(n, H, I // 16),
        # one NVFP4 global scale per expert (the scored harness' and the
        # post-Marlin-collapse layer's shape; the native serving parameter is
        # [E, 2] and stock collapses it to the gate column before its repack)
        "w13_gs": torch.ones(n, dtype=torch.float32, device=dev),
        "w2_gs": torch.ones(n, dtype=torch.float32, device=dev),
        "post_norm_w": (torch.randn(I, device=dev, dtype=torch.float32) * 0.02),
    }


def synth(bs, dev="cuda"):
    """Same routing shape as the real router: top-8 of 32, heavy-tailed."""
    g = torch.Generator(device=dev).manual_seed(1000 + bs)
    x = torch.randn((bs, H), generator=g, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, E), generator=g, device=dev)
    scores = scores + torch.rand((E,), generator=g, device=dev).pow(6) * 4
    r = scores.topk(TOPK, dim=-1)
    w = (r.values / r.values.sum(-1, keepdim=True)).float()
    return {
        "hidden_states": x,
        "topk_ids": r.indices.to(torch.int32).contiguous(),
        "topk_weights": w.contiguous(),
        "config": {
            "bs": bs, "d_hidden": H, "d_expert": H, "n_experts": E,
            "local_start": 0, "local_count": E, "top_k": TOPK, "sharding": "ep8",
        },
    }


def graph_time(fn, iters=50):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(REPO, "problems/moe_w4a16/cand_r19_fc.py"))
    ap.add_argument("--shapes", default="8,32,128,256")
    ap.add_argument("--board", action="store_true",
                    help="DF-off board table, no mkw engine (the off-Hopper path)")
    ap.add_argument("--skip", default="",
                    help="comma list of prepare stages to stub: validate (per-bucket "
                         "graph capture/replay), mkw (T>1024 one-pass engine)")
    ap.add_argument("--ep-offset", type=int, default=0,
                    help="global id of this shard's first expert: repack experts "
                         "[N, N+32) and check generic ids against the fp32 path")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(line_buffering=True)
    print(f"gpu    {torch.cuda.get_device_name(0)} sm{''.join(map(str, torch.cuda.get_device_capability()))}")
    print(f"cand   {os.path.relpath(args.cand, REPO)}  mode={'board (DF off, no mkw)' if args.board else 'file default'}")
    m = load_cand(args.cand)
    if args.board:
        # what the file calls the board path: no counter handshake, no one-pass engine
        m.DEFAULTS = m.DEFAULTS_BOARD
        m._mkw_prepare = lambda *a, **k: None
    for stage in filter(None, (x.strip() for x in args.skip.split(","))):
        fn = {"validate": "_validate_table", "mkw": "_mkw_prepare"}[stage]
        setattr(m, fn, lambda *a, **k: None)
        print(f"skip   prepare stage {stage} ({fn})")
    w = weights(n_experts=2 * E if args.ep_offset else E)
    t0 = time.time()
    state = m.prepare(w)
    torch.cuda.synchronize()
    print(f"prepare {time.time() - t0:.1f}s  mode={state.get('mode')}")
    if state.get("mode") != "fused":
        print("kernel path unavailable here; the file fell back (see its log above)")
        return 1

    bad = 0
    for bs in [int(s) for s in args.shapes.split(",")]:
        d = synth(bs)
        t1 = time.time()
        ref = m._ref_out(d, w)
        torch.cuda.synchronize()
        t2 = time.time()
        print(f"  T={bs:4d}  ref {t2 - t1:6.1f}s", flush=True)
        out = m.kernel_fn(d, state)
        torch.cuda.synchronize()
        t3 = time.time()
        rel = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
        print(f"  T={bs:4d}  eager {t3 - t2:6.1f}s  rel {rel:.2e}", flush=True)
        us, _ = graph_time(lambda: m.kernel_fn(d, state))
        ok = rel < 1.5e-2 and torch.isfinite(out).all()
        bad += 0 if ok else 1
        print(f"  T={bs:4d}  rel {rel:.2e}  graph {us:8.1f} us  {'ok' if ok else 'FAIL'}", flush=True)

    if args.ep_offset:
        # P4: the same kernels with ids in [N, N+32) and lstart=N. The scored
        # harness only ever uses offset 0, but serving ranks 1..7 do not, and
        # kernel_fn's guard hardcodes LOCAL0.
        off = args.ep_offset
        state.update(m._repack(w, off, E))
        torch.cuda.synchronize()
        print(f"  ep shard [{off}, {off + E})  repacked")
        for bs in (8, 128):
            d = m._synth(bs, 4000 + bs)             # 256-way routing, as the judge
            d["config"].update(local_start=off, local_count=E)
            ref = m._torch_path(d, w).float()
            out = m._fused(d["hidden_states"], d["topk_ids"].to(torch.int32),
                           d["topk_weights"], state, m._pick(state, bs), off, E)
            rel = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            us, _ = graph_time(lambda: m._fused(d["hidden_states"], d["topk_ids"].to(torch.int32),
                                                d["topk_weights"], state, m._pick(state, bs), off, E))
            ok = rel < 1.5e-2 and torch.isfinite(out).all()
            bad += 0 if ok else 1
            print(f"  T={bs:4d}  ep-offset rel {rel:.2e}  graph {us:8.1f} us  {'ok' if ok else 'FAIL'}",
                  flush=True)

    print("local_moe_probe: " + ("PASS" if bad == 0 else "FAIL"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
