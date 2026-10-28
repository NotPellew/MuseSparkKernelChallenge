"""Short launches for compute-sanitizer synccheck of the attention rebase candidate.

The flat q_len 8 kernel is attn_kernel<8, true, 0> (full layer, batch > 1). Opus jobs
0010/0021 failed on that kernel. A q_len 1 full launch is included first so a cooperative
launch refusal shows up before the known flat-kernel barrier report.

Usage:
  compute-sanitizer --tool synccheck --kernel-name regex=attn_kernel --print-limit 40 \\
    python3 problems/attention_decode/rebase/vj_sync.py <cand.py>
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

# Short contexts: the role split is in the kernel, not in the context length.
SHAPES = [
    "batch 1, ctx 512, heads tp8, layer full, page 1, dist coherent",
    "batch 1, ctx 512, heads tp8, layer full, page 1, q_len 8, dist coherent",
    "batch 16, ctx 128, heads tp8, layer full, page 1, q_len 8, dist coherent",
    "batch 32, ctx 128, heads tp8, layer full, page 1, q_len 8, dist coherent",
]


def main():
    mod = H.load_module(sys.argv[1])
    for i, shape in enumerate(SHAPES):
        kw = H.parse(shape)
        print(f"SYNC_SHAPE {i} {shape}", flush=True)
        data = reference.generate_input(seed=3100 + i, **kw)
        out = mod.kernel_fn(data)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, reference.collect(data, out))
        print(f"SYNC_DONE {i} ok={ok} {msg.split(' [')[0]}", flush=True)
        if not ok:
            raise SystemExit(2)
    print("SYNC_LAUNCHES_DONE", flush=True)


if __name__ == "__main__":
    main()
