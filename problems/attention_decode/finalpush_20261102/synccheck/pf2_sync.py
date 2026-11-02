"""One eager kernel_fn call of ONE shape, for compute-sanitizer synccheck (the sanitizer aborts a launch at its first
barrier error, so each shape runs in its own process; see run_synccheck_pf2.sh).
Shapes 0-2 take the warp-specialized flat kernels (role-split CTA barriers); 3-6 are per-request controls.
Usage: python3 pf2_sync.py <cand.py> <shape index>
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

SHAPES = [
    "batch 16, ctx 128, heads tp8, layer full, page 1, q_len 8, dist coherent",   # attn_kernel<8, true, 0> (job 0186's)
    "batch 32, ctx 128, heads tp8, layer full, page 1, q_len 8, dist coherent",   # attn_kernel<8, true, 0>
    "batch 16, ctx 128, heads tp8, layer full, page 1, dist coherent",            # attn_kernel<1, true, 0> (never run)
    "batch 1, ctx 512, heads tp8, layer full, page 1, dist coherent",             # per-request controls
    "batch 1, ctx 512, heads tp8, layer full, page 1, q_len 8, dist coherent",
    "batch 16, ctx 4096, heads tp8, layer sliding, page 1, q_len 8, dist soft",
    "batch 1, ctx 4096, heads tp8, layer sliding, page 1, dist soft",
]


def main():
    mod = H.load_module(sys.argv[1])
    i = int(sys.argv[2])
    shape = SHAPES[i]
    print(f"SYNC_SHAPE {i} {shape}", flush=True)
    data = reference.generate_input(seed=3100 + i, **H.parse(shape))
    out = mod.kernel_fn(data)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, reference.collect(data, out))
    print(f"SYNC_DONE {i} ok={ok} {msg.split(' [')[0]}", flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
