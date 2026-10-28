"""Regression: valid M=385 input whose final one-token WGS chunk has no local routes."""
import os
import sys

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402


def main():
    weights = H.local_weights()
    mod = H.load_module(sys.argv[1])
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    warm = reference.generate_input(32, "ep8", 7171)
    mod.kernel_fn(warm, state)
    torch.cuda.synchronize()
    data = reference.generate_input(385, "ep8", 8181)
    ids = torch.arange(8, dtype=torch.int32, device="cuda").repeat(385, 1)
    ids[-1] = torch.arange(32, 40, dtype=torch.int32, device="cuda")
    data["topk_ids"] = ids
    data["topk_weights"] = torch.full((385, 8), 0.125, dtype=torch.float32, device="cuda")
    out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    ok, msg = reference.check_implementation(data, out, weights)
    tail_zero = bool((out[-1] == 0).all())
    print(f"M385_EMPTY_TAIL reference_ok={ok} last_row_zero={tail_zero} {msg}", flush=True)
    if not ok or not tail_zero:
        sys.exit(1)
    print("M385 EMPTY TAIL OK", flush=True)


if __name__ == "__main__":
    main()
