"""One independent R-FEED paired block: fresh prepare, raw A/B and A/A samples."""
import json
import os
import pathlib
import sys

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import harness_local as H  # noqa: E402
import reference  # noqa: E402
from rfeed.soak_rfeed import counter_ok  # noqa: E402

SHAPES = (1, 16, 32, 8, 128, 256, 17, 24, 33, 64)
AA_SHAPES = frozenset((17, 24, 32))


def time9(graph, flush):
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(9)]
    for begin, end in events:
        flush.sum()
        begin.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    return sorted(begin.elapsed_time(end) * 1e3 for begin, end in events)[4]


def main():
    cand, block_id, output = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3])
    rounds = int(os.environ.get("RFEED_BLOCK_ROUNDS", "6"))
    weights = H.local_weights()
    mod = H.load_module(cand)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    dev = state["w"][0].device
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev)
    result = {"block": block_id, "candidate": cand, "rounds": rounds, "shapes": {}, "aa": {}, "correctness": []}
    for bs in SHAPES:
        datas = [reference.generate_input(bs, "ep8", 20261028 + 10000 * block_id + 1000 * k + bs)
                 for k in range(3)]
        graphs = []
        for data in datas:
            base = mod._rfeed_capture(data, state, 0)
            variant = mod._rfeed_capture(data, state, 1)
            copy = mod._rfeed_capture(data, state, 2) if bs in AA_SHAPES else None
            graphs.append((base, variant, copy))
        ab = [([], []) for _ in graphs]
        aa = [([], []) for _ in graphs]
        for rnd in range(2 * rounds):
            for mode in ((0, 1) if (rnd + block_id) % 2 == 0 else (1, 0)):
                for k, (base, variant, _) in enumerate(graphs):
                    ab[k][mode].append(time9((base, variant)[mode][0], flush))
            if bs in AA_SHAPES:
                for rnd_mode in ((0, 2) if (rnd + block_id) % 2 == 0 else (2, 0)):
                    for k, (base, _, copy) in enumerate(graphs):
                        graph = base if rnd_mode == 0 else copy
                        aa[k][0 if rnd_mode == 0 else 1].append(time9(graph[0], flush))
        result["shapes"][str(bs)] = {"A": [x for a, _ in ab for x in a],
                                     "B": [x for _, b in ab for x in b]}
        if bs in AA_SHAPES:
            result["aa"][str(bs)] = {"A": [x for a, _ in aa for x in a],
                                     "B": [x for _, b in aa for x in b]}
        data = datas[0]
        checks = [(0, graphs[0][0]), (1, graphs[0][1])]
        if bs in AA_SHAPES:
            checks.append((2, graphs[0][2]))
        for mode, graph in checks:
            ok, msg = reference.check_implementation(data, graph[1], weights)
            result["correctness"].append({"bs": bs, "mode": mode, "ok": ok, "msg": msg})
        counters = counter_ok(state)
        result["correctness"].append({"bs": bs, "counters": counters})
        print(f"RFEED_BLOCK id={block_id} bs{bs} samples={len(result['shapes'][str(bs)]['A'])} "
              f"counters={counters} correctness={result['correctness'][-3:]}", flush=True)
        del graphs
    for bs in (24, 32):
        data = reference.generate_input(bs, "ep8", 909000 + 1000 * block_id + bs)
        mod._RFEED_MODE = 1
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        counters = counter_ok(state)
        result["correctness"].append({"bs": bs, "fresh_after_mixed": True, "ok": ok, "counters": counters, "msg": msg})
        print(f"RFEED_BLOCK id={block_id} bs{bs} fresh_after_mixed ok={ok} counters={counters} {msg}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1))
    print(f"RFEED_BLOCK id={block_id} wrote {output}", flush=True)


if __name__ == "__main__":
    main()
