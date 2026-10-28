"""Focused mixed-mode correctness probe for the R-FEED MMAX=32 variant."""
import os
import sys

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402
from rfeed.soak_rfeed import counter_ok  # noqa: E402


def main():
    cand = sys.argv[1]
    weights = H.local_weights()
    mod = H.load_module(cand)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    failures = 0
    for bs in (24, 32):
        data = reference.generate_input(bs, "ep8", 7717 + bs)
        graphs = [mod._rfeed_capture(data, state, mode) for mode in (0, 1)]
        for i in range(24):
            mode = i & 1
            graphs[mode][0].replay()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, graphs[mode][1], weights)
            counters = counter_ok(state)
            print(f"bs{bs} replay={i} mode={mode} ok={ok} counters={counters} {msg}", flush=True)
            failures += not ok or not counters
        fresh = reference.generate_input(bs, "ep8", 9917 + bs)
        mod._RFEED_MODE = 1
        out = mod.kernel_fn(fresh, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(fresh, out, weights)
        counters = counter_ok(state)
        print(f"bs{bs} fresh-after-mixed ok={ok} counters={counters} {msg}", flush=True)
        failures += not ok or not counters
        del graphs
    print("FOCUS ALL OK" if failures == 0 else f"FOCUS FAILURES {failures}")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
