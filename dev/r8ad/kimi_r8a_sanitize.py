import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AD = os.path.join(ROOT, "problems", "attention_decode")
sys.path.insert(0, AD)
import reference
from harness_ad import load_module, parse


def main():
    mod = load_module(os.path.abspath(sys.argv[1]))
    nsplit = int(sys.argv[2])
    variant = int(sys.argv[3])
    shape = sys.argv[4] if len(sys.argv) > 4 else "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist normal"
    data = reference.generate_input(seed=9157, **parse(shape))
    mod._run_wv8(data, (nsplit, variant))
    torch.cuda.synchronize()
    print(f"SANITIZER_TARGET_OK nsplit={nsplit} variant={variant} shape={shape}", flush=True)


if __name__ == "__main__":
    main()
