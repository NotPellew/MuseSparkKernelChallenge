"""Opus review (lesson 4, local 5070 Ti only -- NOT H200 numbers): for each frozen lzk (layer, bucket), cold-L2 graph
replay time of kernel_fn at the bucket's scored m and at nearby m of the same bucket, lzk entry vs the plain incumbent
it replaced. A nearby m whose lzk/incumbent ratio is much worse than at the scored m would be a red flag."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_check as ec  # noqa: E402
import reference  # noqa: E402

NEAR = {1: [1], 8: [2, 4, 5, 7, 8], 16: [9, 12, 16], 32: [17, 24, 31, 32]}


def main():
    mod = ec.load(sys.argv[1])
    weights = reference.generate_weights(4242)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    for key, c in mod.LZK_TABLE.items():  # adopt entries refused for co-residency on this smaller GPU
        layer, m = key
        if state["table"][key][0] == "lzk":
            continue
        enc, why = mod._lzk_encode(weights[layer])
        assert enc is not None and mod._lzk_verify(weights[layer], enc) is None
        enc["ecols"] = []
        state.setdefault("lz", {})[layer] = enc
        state["lz_inc"][key] = state["table"][key]
        state["table"][key] = c
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device="cuda")
    for key, c in sorted(mod.LZK_TABLE.items()):
        layer, b = key
        inc = state["lz_inc"][key]
        row = []
        for m in NEAR[b]:
            data = reference.generate_input(m, layer, seed=99 + m)
            ts = {}
            for tag, ch in (("lzk", c), ("inc", inc)):
                state["table"][key] = ch
                ts[tag] = mod._graph_time(lambda: mod.kernel_fn(data, state), flush, 60)
            state["table"][key] = c
            row.append(f"m{m}: {ts['lzk']:.1f}/{ts['inc']:.1f}={ts['inc'] / ts['lzk']:.2f}x")
        print(f"[near] {layer[:3]}{b} {mod._fmt(c)} vs {mod._fmt(inc)} (lzk us/inc us=speedup): " + "  ".join(row),
              flush=True)


if __name__ == "__main__":
    main()
